"""
Continual learning experiment with the RLSD objective.

Mirrors :mod:`tinker_cookbook.recipes.sdft.run_continual_learning` exactly,
but swaps the SDFT distillation loss for RLSD (verifier-driven GRPO with
per-token teacher reweighting; see :mod:`tinker_cookbook.distillation.rlsd`).
Defaults match the SDFT recipe README's "Key Parameters" section for the
``Qwen/Qwen3.5-35B-A3B`` continual-learning experiment.

Usage::

    # Full 2-stage run, defaults from the SDFT README Key Parameters
    uv run python -m tinker_cookbook.recipes.sdft.run_continual_learning_rlsd

    # Single configuration
    uv run python -m tinker_cookbook.recipes.sdft.run_continual_learning_rlsd \\
        learning_rates=5e-4 stages=1

    # Debug-scale smoke test
    uv run python -m tinker_cookbook.recipes.sdft.run_continual_learning_rlsd \\
        batch_size=2 max_tokens=256 max_steps=2 \\
        wandb_project=rlsd-continual-smoke log_root=/tmp/rlsd_smoke
"""

import asyncio
import json
import logging
import math
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import chz

from tinker_cookbook import checkpoint_utils, renderers
from tinker_cookbook.distillation import rlsd
from tinker_cookbook.recipes.sdft.datasets import (
    load_science_from_arrow,
    load_tooluse_from_arrow,
)
from tinker_cookbook.recipes.sdft.eval import (
    evaluate_science_correctness,
    evaluate_tooluse_correctness,
)
from tinker_cookbook.rl.problem_env import ProblemGroupBuilder
from tinker_cookbook.rl.types import EnvGroupBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

logger = logging.getLogger(__name__)


# SDFT README "Key Parameters" defaults for Qwen/Qwen3.5-35B-A3B:
MODEL_NAME = "Qwen/Qwen3.5-35B-A3B"
LORA_RANK = 64                      # README: "64 for Qwen/Qwen3.5-35B-A3B"
GROUPS_PER_BATCH = 32               # README Key Parameters
MAX_TOKENS = 2048                   # README Key Parameters
THINKING_FORMAT = True              # README invocation example
DATA_DIR = "~/Self-Distillation/data"
EVAL_EVERY = 10
SAVE_EVERY = 100


# ---------------------------------------------------------------------------
# Verifier closures (ground-truth extracted from the SDFT golden answers)
# ---------------------------------------------------------------------------


def _extract_science_answer_letter(golden_answer: str) -> str:
    """Pull the canonical letter (A/B/C/D) from a science golden answer.

    SDFT science golden answers come in two formats:

    - Original (``thinking_format=False``):
      ``<reasoning>...</reasoning>\\n<answer>X</answer>``
    - Thinking (``thinking_format=True``):
      ``{reasoning}\\n\\nThe answer is X.``

    We try the XML form first, then fall back to the "answer is" pattern,
    then a final-letter scan. Returns "" if nothing parseable.
    """
    import re

    m = re.search(r"<answer>\s*([A-D])\s*</answer>", golden_answer)
    if m:
        return m.group(1)
    m = re.search(r"[Tt]he answer is\s*([A-D])", golden_answer)
    if m:
        return m.group(1)
    matches = re.findall(r"\b([A-D])\b", golden_answer)
    if matches:
        return matches[-1]
    return ""


def _parse_tooluse_golden_to_steps(golden_text: str) -> list[dict[str, str]]:
    """Parse a tooluse golden-answer string into the eval format.

    The SDFT loader stringifies the golden response via ``"\\n".join(...)``,
    yielding lines like::

        Action: get_weather
        Action Input: {"city": "London"}

    We parse those lines back into ``[{"Action": ..., "Action_Input": ...}, ...]``
    so we can reuse :func:`evaluate_tooluse_correctness` (which expects that
    schema).
    """
    import re

    actions = re.findall(r"Action:\s*(\w+)", golden_text)
    inputs = re.findall(r"Action Input:\s*(\{.*?\})", golden_text, re.DOTALL)
    n = max(len(actions), len(inputs))
    steps: list[dict[str, str]] = []
    for i in range(n):
        steps.append(
            {
                "Action": actions[i] if i < len(actions) else "",
                "Action_Input": inputs[i] if i < len(inputs) else "{}",
            }
        )
    return steps


def _make_science_verifier(golden_answer: str) -> Callable[[str, object], bool]:
    """Closure verifier: 1 iff student response extracts the same letter."""
    truth = _extract_science_answer_letter(golden_answer)

    def verify(response: str, _golden: object) -> bool:
        if not truth:
            return False
        return evaluate_science_correctness([response], [truth])[0] == 1

    return verify


def _make_tooluse_verifier(golden_answer: str) -> Callable[[str, object], bool]:
    """Closure verifier: 1 iff student actions/inputs match the golden steps."""
    steps = _parse_tooluse_golden_to_steps(golden_answer)

    def verify(response: str, _golden: object) -> bool:
        if not steps:
            return False
        return evaluate_tooluse_correctness([response], [steps])[0] == 1

    return verify


# ---------------------------------------------------------------------------
# RLSDDataset — yields verifier-bearing env builders + golden answers
# ---------------------------------------------------------------------------


class RLSDDataset:
    """Like ``SDFTDataset`` but builds ``VerifiableEnv`` groups with size > 1.

    For each prompt in a batch, builds a :class:`ProblemGroupBuilder` whose
    factory returns ``group_size`` independent :class:`rlsd.VerifiableEnv`
    instances — each rollout receives the binary verifier reward, and the
    GRPO advantage is computed within the group.
    """

    def __init__(
        self,
        questions: list[str],
        golden_answers: list[str],
        batch_size: int,
        group_size: int,
        renderer: renderers.Renderer,
        verifier_factory: Callable[[str], Callable[[str, object], bool]],
        dataset_name: str = "rlsd",
        system_prompt: str | None = None,
    ):
        assert len(questions) == len(golden_answers)
        self.questions = questions
        self.golden_answers = golden_answers
        self.batch_size = batch_size
        self.group_size = group_size
        self.renderer = renderer
        self.verifier_factory = verifier_factory
        self.dataset_name = dataset_name
        self.system_prompt = system_prompt

    def get_batch(
        self, index: int
    ) -> tuple[Sequence[EnvGroupBuilder], list[str], list[str]]:
        batch_start = index * self.batch_size
        batch_end = min((index + 1) * self.batch_size, len(self.questions))
        assert batch_start < batch_end, f"Batch index {index} out of range"

        batch_questions = self.questions[batch_start:batch_end]
        batch_golden = self.golden_answers[batch_start:batch_end]

        builders = [
            ProblemGroupBuilder(
                env_thunk=partial(
                    rlsd.VerifiableEnv,
                    question,
                    golden,
                    self.verifier_factory(golden),
                    self.renderer,
                    None,
                    self.system_prompt,
                ),
                num_envs=self.group_size,
                dataset_name=self.dataset_name,
            )
            for question, golden in zip(batch_questions, batch_golden)
        ]
        return builders, batch_questions, batch_golden

    def __len__(self) -> int:
        return math.ceil(len(self.questions) / self.batch_size)


# ---------------------------------------------------------------------------
# Experiment config
# ---------------------------------------------------------------------------


@chz.chz
class ExperimentConfig:
    """Continual-learning experiment with RLSD objective.

    Defaults match the SDFT recipe README's Key Parameters for
    ``Qwen/Qwen3.5-35B-A3B``.
    """

    # Model + data (SDFT README Key Parameters)
    model_name: str = MODEL_NAME
    data_dir: str = DATA_DIR
    lora_rank: int = LORA_RANK
    batch_size: int = GROUPS_PER_BATCH
    max_tokens: int = MAX_TOKENS
    thinking_format: bool = THINKING_FORMAT

    # What to run
    learning_rates: str = "5e-4"        # user-specified
    stages: str = "1,2"

    # RLSD-specific (paper §5.1)
    group_size: int = 8                 # RLSD-mandatory (σ_G > 0)
    epsilon_w: float = 0.2
    lambda_init: float = 0.5
    lambda_decay_steps: int = 50
    # Privileged-teacher context for the science stage. Per paper §5.1, RLSD
    # uses only the final ground-truth answer (no reasoning trace) to keep
    # privileged-information leakage minimal. Set ``False`` to fall back on
    # the dataset's full reasoning-chain golden answer (matches what SDFT
    # uses) — useful for ablating this knob.
    answer_only_privileged_context: bool = True

    # Logging
    log_root: str = "/tmp/tinker-rlsd-continual"
    wandb_project: str | None = None
    base_url: str | None = None

    # Control
    max_steps: int | None = None
    dry_run: bool = False

    def get_learning_rates(self) -> list[float]:
        return [float(lr.strip()) for lr in self.learning_rates.split(",")]

    def get_stages(self) -> list[int]:
        return [int(s.strip()) for s in self.stages.split(",")]


# ---------------------------------------------------------------------------
# Single-stage runner
# ---------------------------------------------------------------------------


async def run_rlsd_stage(
    config: ExperimentConfig,
    task: str,  # "tooluse" or "science"
    learning_rate: float,
    renderer_name: str,
    log_path: str,
    wandb_name: str | None = None,
    load_checkpoint_path: str | None = None,
) -> str | None:
    """Run RLSD training on ``task`` and return the saved sampler path."""
    expanded_data_dir = str(Path(config.data_dir).expanduser())
    tokenizer = get_tokenizer(config.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)

    if task == "tooluse":
        train_q, train_a, _, _ = load_tooluse_from_arrow(f"{expanded_data_dir}/tooluse_data")
        verifier_factory = _make_tooluse_verifier
        system_prompt = None
    elif task == "science":
        train_q, train_a, _, _ = load_science_from_arrow(
            f"{expanded_data_dir}/science_data",
            thinking_format=config.thinking_format,
            for_sft=False,
        )
        verifier_factory = _make_science_verifier
        system_prompt = None
        if config.answer_only_privileged_context:
            answer_only = []
            for golden in train_a:
                letter = _extract_science_answer_letter(golden)
                answer_only.append(f"The answer is {letter}." if letter else golden)
            kept = sum(1 for a, b in zip(train_a, answer_only) if a != b)
            logger.info(
                f"answer_only_privileged_context=True: replaced {kept}/{len(train_a)} "
                f"science golden_answers with 'The answer is X.' (was avg "
                f"{sum(len(g) for g in train_a)//len(train_a)} chars; now "
                f"{sum(len(g) for g in answer_only)//len(answer_only)} chars)"
            )
            train_a = answer_only
    else:
        raise ValueError(f"Unknown task: {task}")

    train_dataset = RLSDDataset(
        questions=train_q,
        golden_answers=train_a,
        batch_size=config.batch_size,
        group_size=config.group_size,
        renderer=renderer,
        verifier_factory=verifier_factory,
        dataset_name=f"rlsd_{task}",
        system_prompt=system_prompt,
    )

    rlsd_config = rlsd.Config(
        model_name=config.model_name,
        renderer_name=renderer_name,
        lora_rank=config.lora_rank,
        base_url=config.base_url,
        learning_rate=learning_rate,
        max_tokens=config.max_tokens,
        group_size=config.group_size,
        epsilon_w=config.epsilon_w,
        lambda_init=config.lambda_init,
        lambda_decay_steps=config.lambda_decay_steps,
        teacher_sync_every=None,  # static teacher per user
        eval_every=EVAL_EVERY,
        save_every=SAVE_EVERY,
        log_path=log_path,
        wandb_project=config.wandb_project,
        wandb_name=wandb_name,
        load_checkpoint_path=load_checkpoint_path,
        max_steps=config.max_steps,
    )

    await rlsd.main(rlsd_config, train_dataset, test_dataset=None)

    ckpt = checkpoint_utils.get_last_checkpoint(log_path)
    if ckpt and ckpt.state_path:
        return ckpt.state_path
    return None


# ---------------------------------------------------------------------------
# Two-stage experiment loop
# ---------------------------------------------------------------------------


async def run_single(
    config: ExperimentConfig,
    learning_rate: float,
    stage: int,
    renderer_name: str,
    stage1_checkpoints: dict[str, str | None],
) -> dict:
    """Run a single (lr, stage) configuration and return its result record."""
    lr_str = f"{learning_rate:.0e}".replace("+", "")
    run_id = f"stage{stage}_rlsd_lr{lr_str}"
    log_path = f"{config.log_root}/{run_id}"
    task = "tooluse" if stage == 1 else "science"

    load_checkpoint_path = None
    if stage == 2:
        s1_key = f"stage1_lr{lr_str}"
        load_checkpoint_path = stage1_checkpoints.get(s1_key)
        if not load_checkpoint_path:
            logger.warning(f"No stage 1 checkpoint for {s1_key}, skipping {run_id}")
            return {"run_id": run_id, "error": "no_stage1_checkpoint"}

    logger.info(f"\n{'=' * 60}")
    logger.info(f"  Running: {run_id}  |  LR={learning_rate}  Stage={stage}  Task={task}")
    if load_checkpoint_path:
        logger.info(f"  Loading from: {load_checkpoint_path}")
    logger.info(f"  Log path: {log_path}")
    logger.info(f"{'=' * 60}\n")

    if config.dry_run:
        return {"run_id": run_id, "dry_run": True}

    checkpoint_path = await run_rlsd_stage(
        config,
        task,
        learning_rate,
        renderer_name,
        log_path,
        wandb_name=run_id,
        load_checkpoint_path=load_checkpoint_path,
    )

    result = {
        "run_id": run_id,
        "method": "rlsd",
        "learning_rate": learning_rate,
        "stage": stage,
        "task": task,
        "checkpoint_path": checkpoint_path,
        "log_path": log_path,
    }
    Path(log_path).mkdir(parents=True, exist_ok=True)
    with open(f"{log_path}/run_result.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


async def cli_main(config: ExperimentConfig) -> None:
    """Run the 2-stage RLSD continual-learning experiment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    learning_rates = config.get_learning_rates()
    stages = config.get_stages()
    logger.info(f"Method: rlsd  |  Learning rates: {learning_rates}  |  Stages: {stages}")
    logger.info(f"Model: {config.model_name}  |  LoRA rank: {config.lora_rank}")
    logger.info(
        f"groups_per_batch={config.batch_size}  group_size={config.group_size}  "
        f"max_tokens={config.max_tokens}  thinking_format={config.thinking_format}"
    )
    logger.info(
        f"RLSD: lambda_init={config.lambda_init} lambda_decay_steps={config.lambda_decay_steps} "
        f"epsilon_w={config.epsilon_w} teacher_sync=None"
    )
    logger.info(f"Log root: {config.log_root}  |  wandb project: {config.wandb_project}")

    renderer_name = await checkpoint_utils.resolve_renderer_name_from_checkpoint_or_default_async(
        model_name=config.model_name,
        explicit_renderer_name=None,
        load_checkpoint_path=None,
        base_url=config.base_url,
    )

    stage1_checkpoints: dict[str, str | None] = {}
    if 1 in stages:
        for lr in learning_rates:
            result = await run_single(
                config, lr, stage=1, renderer_name=renderer_name, stage1_checkpoints={}
            )
            lr_str = f"{lr:.0e}".replace("+", "")
            stage1_checkpoints[f"stage1_lr{lr_str}"] = result.get("checkpoint_path")

        Path(config.log_root).mkdir(parents=True, exist_ok=True)
        with open(f"{config.log_root}/stage1_checkpoints.json", "w") as f:
            json.dump(stage1_checkpoints, f, indent=2)
        logger.info(f"Stage 1 checkpoints: {json.dumps(stage1_checkpoints, indent=2)}")

    if 1 not in stages and 2 in stages:
        ckpt_file = f"{config.log_root}/stage1_checkpoints.json"
        if Path(ckpt_file).exists():
            with open(ckpt_file) as f:
                stage1_checkpoints = json.load(f)
            logger.info(f"Loaded stage 1 checkpoints from {ckpt_file}")
        else:
            logger.error(f"No stage 1 checkpoints found at {ckpt_file}")
            return

    if 2 in stages:
        for lr in learning_rates:
            await run_single(
                config, lr, stage=2, renderer_name=renderer_name,
                stage1_checkpoints=stage1_checkpoints,
            )

    logger.info("\n" + "=" * 60)
    logger.info("  RLSD CONTINUAL-LEARNING EXPERIMENT COMPLETE")
    logger.info(f"  Results in: {config.log_root}")
    logger.info("=" * 60)


if __name__ == "__main__":
    config = chz.entrypoint(ExperimentConfig)
    asyncio.run(cli_main(config))
