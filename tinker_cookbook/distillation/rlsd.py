"""RLVR with Self-Distillation (RLSD), Yang et al. 2026
(https://arxiv.org/abs/2604.03128).

Slot-in alternative to :mod:`tinker_cookbook.distillation.sdft` that combines
GRPO-style verifier rewards with the same privileged teacher SDFT uses, but
applies the teacher's per-token logprob signal as a *magnitude* modulation of
the existing GRPO advantage rather than as a distribution-matching loss.
Concretely, after the standard group-relative scalar advantage ``A`` is
computed, each token's advantage is rescaled by::

    Â_t = A · ((1 - λ_t) + λ_t · clip(exp(sign(A) · Δ_t), 1 - ε_w, 1 + ε_w))

where ``Δ_t = log π_T(y_t|x,r,y_<t) - log π_S(y_t|x,y_<t)`` and ``r`` is the
ground-truth answer in the privileged teacher's context. The ``sign(A)``
factor keeps gradient *direction* under the verifier's exclusive control —
the teacher only modulates magnitude — which avoids the privileged-context
leakage that breaks naive distribution matching against a teacher
conditioned on the answer. The reweighted advantage is plugged straight
into Tinker's ``importance_sampling`` per-token loss; no custom kernel.

Teacher prompts and teacher-forced sequence assembly are reused from SDFT
verbatim (``build_sdft_teacher_prompt``, ``_extract_completion_tokens``,
``_build_teacher_forced_sequence``). The only RLSD-specific code is the
reweighting in :func:`compute_rlsd_advantages` and the verifier-bearing
:class:`VerifiableEnv`.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import chz
import tinker
import torch

from tinker_cookbook import checkpoint_utils, model_info, renderers
from tinker_cookbook.display import colorize_example
from tinker_cookbook.distillation.sdft import (
    DEFAULT_DEMO_TEMPLATE,
    _build_teacher_forced_sequence,
    _extract_completion_tokens,
    build_sdft_teacher_prompt,
)
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator, SamplingClientEvaluatorBuilder
from tinker_cookbook.rl.data_processing import (
    assemble_training_data,
    compute_advantages,
)
from tinker_cookbook.rl.metric_util import RLTestSetEvaluator, compute_trajectory_metrics
from tinker_cookbook.rl.problem_env import ProblemEnv
from tinker_cookbook.rl.rollouts import do_group_rollout_and_filter_constant_reward
from tinker_cookbook.rl.train import (
    save_checkpoint_and_get_sampling_client,
    train_step,
)
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    RLDataset,
    StepResult as _StepResult,
    TrajectoryGroup,
)
from tinker_cookbook.utils import ml_log, trace

logger = logging.getLogger(__name__)


@runtime_checkable
class RLSDBatchProvider(Protocol):
    """Protocol for RLSD datasets.

    Returns ``(env_group_builders, questions, golden_answers)``. Each
    ``EnvGroupBuilder`` must build verifier-bearing envs (e.g.
    :class:`VerifiableEnv`) so that each rollout receives a binary reward.
    The ``golden_answers`` are used to construct the privileged-context
    teacher prompts.
    """

    def get_batch(
        self, index: int
    ) -> tuple[Sequence[EnvGroupBuilder], list[str], list[str]]: ...

    def __len__(self) -> int: ...


class VerifiableEnv(ProblemEnv):
    """Single-turn env with a custom verifier callable.

    Mirrors :class:`tinker_cookbook.distillation.datasets.PromptOnlyEnv` but
    routes correctness through a ``verifier(response, golden) -> bool``
    closure so the trajectory reward is the binary verifier score (no
    format-shaping component, ``format_coef=0``). RLSD requires this so
    that group-relative advantages are non-degenerate.

    Termination discipline: reward is 0 unless the renderer's
    ``parse_response`` succeeds (which for thinking-mode renderers like
    ``qwen3_5`` requires the response to contain the closing ``</think>``
    tag and the EOS marker ``<|im_end|>``). Without this, RLSD's binary
    verifier reward provides no gradient pressure to terminate, and stage
    2 training induces runaway-generation pathology.
    """

    def __init__(
        self,
        prompt: str,
        golden_answer: Any,
        verifier: Callable[[str, Any], bool],
        renderer: renderers.Renderer,
        convo_prefix: list[renderers.Message] | None = None,
        system_prompt: str | None = None,
    ):
        prefix: list[renderers.Message] = []
        if system_prompt:
            prefix.append({"role": "system", "content": system_prompt})  # type: ignore[typeddict-item]
        if convo_prefix:
            prefix.extend(convo_prefix)
        super().__init__(renderer, convo_prefix=prefix, format_coef=0.0)
        self.prompt = prompt
        self.golden_answer = golden_answer
        self.verifier = verifier

    def get_question(self) -> str:
        return self.prompt

    def check_format(self, sample_str: str) -> bool:
        return True  # format is verified by the answer extractor inside the verifier

    def check_answer(self, sample_str: str) -> bool:
        try:
            return bool(self.verifier(sample_str, self.golden_answer))
        except Exception as e:
            logger.warning(f"verifier raised: {e!r}; treating as incorrect")
            return False

    def get_reference_answer(self) -> str:
        return str(self.golden_answer)

    async def step(self, action, *, extra=None):  # type: ignore[override]
        """Reward = 1 only if response is correct AND well-terminated.

        The renderer's ``parse_response`` returns ``success=False`` precisely
        when the response lacks the closing ``</think>`` tag (and, for
        ``qwen3_5``, the ``<|im_end|>`` EOS marker). Rolling those into the
        binary verifier reward gives RLSD direct gradient pressure to emit
        terminator tokens, which the verifier-only signal would otherwise
        ignore. Without this, stage 2 training induces a runaway-generation
        pathology where the student keeps drafting `Thought:/Action:/...` until
        the response hits ``max_tokens``.
        """
        message, parse_success = self.renderer.parse_response(action)
        content = renderers.get_text_content(message)
        correct_answer = float(self.check_answer(content))
        structure_ok = float(parse_success)
        total_reward = correct_answer * structure_ok
        return _StepResult(
            reward=total_reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_condition,
            metrics={
                "format": structure_ok,
                "correct": correct_answer,
                "structure_ok": structure_ok,
            },
        )


def _trajectory_scalar_advantage(advantages_T: torch.Tensor, mask_T: torch.Tensor) -> float:
    """Recover the per-trajectory scalar advantage A from the broadcast tensor.

    :func:`tinker_cookbook.rl.data_processing.assemble_training_data`
    broadcasts a single ``traj_advantage`` to all action tokens, so any
    masked entry holds the same value. We average across the masked
    positions for numerical safety; if no positions are masked, return 0.
    """
    mass = mask_T.sum().item()
    if mass <= 0:
        return 0.0
    return float((advantages_T * mask_T).sum().item() / mass)


@trace.scope
async def compute_rlsd_advantages(
    data_D: list[tinker.Datum],
    metadata_D: list[dict[str, int]],
    teacher_client: tinker.SamplingClient,
    teacher_prompts_P: list[tinker.ModelInput],
    *,
    lambda_t: float,
    epsilon_w: float = 0.2,
    max_context_length: int = 32768,
) -> dict[str, float]:
    """Reweight each datum's per-token advantage in place per the RLSD formula.

    Replaces ``data_D[i].loss_fn_inputs["advantages"]`` with
    ``Â_t = A · ((1 - λ_t) + λ_t · clip(exp(sign(A) · Δ_t), 1 - ε_w, 1 + ε_w))``.

    Args:
        data_D: Datums from rollout (must carry ``advantages``, ``logprobs``,
            ``mask`` in ``loss_fn_inputs``).
        metadata_D: Per-datum metadata with ``group_idx`` mapping to
            ``teacher_prompts_P`` (one teacher prompt per problem/group).
        teacher_client: Sampling client for the teacher (same model, with
            privileged context). Static for the whole run when
            ``teacher_sync_every`` is None.
        teacher_prompts_P: Per-problem privileged-context prompts built via
            :func:`build_sdft_teacher_prompt`.
        lambda_t: Current λ in [0, 1] from the linear schedule. λ=0
            disables RLSD reweighting (factor=1, recovers vanilla GRPO).
        epsilon_w: Credit-redistribution clip bound (paper default 0.2).
        max_context_length: Token cap for teacher-forced sequence.
    """
    # Step 1: build teacher-forced sequences over the student's completion.
    teacher_full_sequences_D: list[tinker.ModelInput] = []
    teacher_prompt_lengths_D: list[int] = []
    completion_lengths_D: list[int] = []
    truncated_count = 0

    for i, datum in enumerate(data_D):
        group_idx = metadata_D[i]["group_idx"]
        teacher_prompt = teacher_prompts_P[group_idx]

        completion_tokens, teacher_prompt_len, _, was_truncated = _extract_completion_tokens(
            datum, teacher_prompt, max_context_length
        )
        if was_truncated:
            truncated_count += 1

        if not completion_tokens:
            teacher_full_sequences_D.append(teacher_prompt)
            teacher_prompt_lengths_D.append(teacher_prompt_len)
            completion_lengths_D.append(0)
            continue

        teacher_full = _build_teacher_forced_sequence(teacher_prompt, completion_tokens)
        teacher_full_sequences_D.append(teacher_full)
        teacher_prompt_lengths_D.append(teacher_prompt_len)
        completion_lengths_D.append(len(completion_tokens))

    # Step 2: teacher logprobs in parallel.
    teacher_logprobs_D = await asyncio.gather(
        *[
            teacher_client.compute_logprobs_async(teacher_full)
            for teacher_full in teacher_full_sequences_D
        ]
    )

    # Step 3: per-token reweighting.
    sum_delta = 0.0
    sum_w = 0.0
    sum_clip_low = 0.0
    sum_clip_high = 0.0
    sum_positions = 0.0

    for i, datum in enumerate(data_D):
        mask = datum.loss_fn_inputs["mask"].to_torch()
        student_lp = datum.loss_fn_inputs["logprobs"].to_torch()
        advantages = datum.loss_fn_inputs["advantages"].to_torch()
        A = _trajectory_scalar_advantage(advantages, mask)
        sign_A = 0.0 if A == 0.0 else (1.0 if A > 0 else -1.0)

        completion_len = completion_lengths_D[i]
        teacher_prompt_len = teacher_prompt_lengths_D[i]

        if completion_len == 0 or sign_A == 0.0:
            # λ doesn't matter when sign(A)=0 → w=1 → factor=1 → Â=A.
            # Nothing to overwrite (advantages already broadcast to A everywhere).
            continue

        raw_teacher_lps = teacher_logprobs_D[i]
        teacher_completion_lps = [
            lp if lp is not None else 0.0
            for lp in raw_teacher_lps[teacher_prompt_len : teacher_prompt_len + completion_len]
        ]
        teacher_lp_T = torch.tensor(teacher_completion_lps, dtype=torch.float32)

        completion_mask_indices = torch.where(mask > 0)[0]
        num_tokens = min(len(teacher_lp_T), len(completion_mask_indices))
        if num_tokens == 0:
            continue

        # Gather student logprobs at the masked completion positions and
        # compute Δ_t = log P_T - log P_S.
        idx = completion_mask_indices[:num_tokens]
        student_lp_T = student_lp[idx].to(torch.float32)
        delta_T = teacher_lp_T[:num_tokens] - student_lp_T

        # w_t = exp(sign(A) · Δ_t); pre-clip and post-clip diagnostics.
        w_T = torch.exp(sign_A * delta_T)
        clipped_T = w_T.clamp(min=1.0 - epsilon_w, max=1.0 + epsilon_w)
        factor_T = (1.0 - lambda_t) + lambda_t * clipped_T

        # Overwrite per-token advantages with Â_t = A · factor.
        new_advantages = advantages.clone()
        new_advantages[idx] = A * factor_T
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(new_advantages)

        # Diagnostics.
        sum_delta += float(delta_T.sum().item())
        sum_w += float(w_T.sum().item())
        sum_clip_low += float((w_T < 1.0 - epsilon_w).sum().item())
        sum_clip_high += float((w_T > 1.0 + epsilon_w).sum().item())
        sum_positions += float(num_tokens)

    metrics: dict[str, float] = {"rlsd/lambda": lambda_t}
    if sum_positions > 0:
        metrics["rlsd/mean_delta"] = sum_delta / sum_positions
        metrics["rlsd/mean_w"] = sum_w / sum_positions
        metrics["rlsd/clip_low_frac"] = sum_clip_low / sum_positions
        metrics["rlsd/clip_high_frac"] = sum_clip_high / sum_positions
    return metrics


@chz.chz
class Config:
    """Configuration for RLSD training.

    Defaults match the SDFT recipe README's Key Parameters for the 35B-A3B
    continual-learning experiment, except for ``group_size`` (RLSD requires
    a non-degenerate group) and the RLSD-specific λ schedule + ε_w (paper
    §5.1).
    """

    # Model
    model_name: str
    renderer_name: str | None = None
    lora_rank: int = 64
    base_url: str | None = None

    # Training
    learning_rate: float = 5e-4
    max_tokens: int = 2048
    temperature: float = 1.0
    group_size: int = 8

    # RLSD-specific (paper §5.1)
    epsilon_w: float = 0.2
    lambda_init: float = 0.5
    lambda_decay_steps: int = 50
    teacher_sync_every: int | None = None  # None = static teacher (no sync)
    demo_template: str = DEFAULT_DEMO_TEMPLATE
    system_prompt: str | None = None
    max_context_length: int = 32768

    # Eval / infra
    evaluator_builders: list[SamplingClientEvaluatorBuilder] = chz.field(default_factory=list)
    eval_every: int = 10
    save_every: int = 100
    num_substeps: int = 1
    log_path: str = chz.field(munger=lambda _, s: str(Path(s).expanduser()))
    wandb_project: str | None = None
    wandb_name: str | None = None
    load_checkpoint_path: str | None = None
    max_steps: int | None = None


def _lambda_schedule(i_batch: int, lambda_init: float, decay_steps: int) -> float:
    """Linear decay from ``lambda_init`` to 0 over ``decay_steps`` (paper §5.1)."""
    if decay_steps <= 0:
        return 0.0
    return max(0.0, lambda_init * (1.0 - i_batch / decay_steps))


@trace.scope
async def main(
    cfg: Config,
    rlsd_dataset: RLSDBatchProvider,
    test_dataset: RLDataset | None = None,
) -> None:
    """RLSD training loop.

    Each step: roll out groups → group-relative advantages → reweight via
    :func:`compute_rlsd_advantages` → optimize with Tinker's
    ``importance_sampling`` loss.
    """
    ml_logger = ml_log.setup_logging(
        log_dir=cfg.log_path,
        wandb_project=cfg.wandb_project,
        config=cfg,
        wandb_name=cfg.wandb_name,
    )
    store = ml_logger.store

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pylatexenc").setLevel(logging.WARNING)

    resume_info = checkpoint_utils.get_last_checkpoint(cfg.log_path)
    start_batch = resume_info.batch if resume_info else 0

    service_client = tinker.ServiceClient(base_url=cfg.base_url)
    user_metadata: dict[str, str] = {}
    if wandb_link := ml_logger.get_logger_url():
        user_metadata["wandb_link"] = wandb_link
    checkpoint_utils.add_renderer_name_to_user_metadata(user_metadata, cfg.renderer_name)
    model_info.warn_if_renderer_not_recommended(cfg.model_name, cfg.renderer_name)

    if resume_info:
        await checkpoint_utils.check_renderer_name_for_checkpoint_async(
            service_client, resume_info.state_path, cfg.renderer_name
        )
        training_client = (
            await service_client.create_training_client_from_state_with_optimizer_async(
                resume_info.state_path, user_metadata=user_metadata
            )
        )
        logger.info(f"Resumed training from {resume_info.state_path}")
    elif cfg.load_checkpoint_path:
        await checkpoint_utils.check_renderer_name_for_checkpoint_async(
            service_client, cfg.load_checkpoint_path, cfg.renderer_name
        )
        training_client = await service_client.create_training_client_from_state_async(
            cfg.load_checkpoint_path, user_metadata=user_metadata
        )
        logger.info(f"Loaded weights from {cfg.load_checkpoint_path}")
    else:
        training_client = await service_client.create_lora_training_client_async(
            cfg.model_name, rank=cfg.lora_rank, user_metadata=user_metadata
        )

    tokenizer = training_client.get_tokenizer()
    assert cfg.renderer_name is not None, "renderer_name must be set (resolve before calling main)"
    renderer = renderers.get_renderer(cfg.renderer_name, tokenizer=tokenizer)

    num_batches = len(rlsd_dataset)
    if cfg.max_steps is not None:
        num_batches = min(cfg.max_steps, num_batches)
    logger.info(f"Will train on {num_batches} batches")

    evaluators: list[SamplingClientEvaluator] = [e() for e in cfg.evaluator_builders]
    if test_dataset is not None:
        evaluators.append(RLTestSetEvaluator(test_dataset, max_tokens=cfg.max_tokens))

    teacher_client = service_client.create_sampling_client(base_model=cfg.model_name)
    logger.info(f"Created static teacher sampling client for {cfg.model_name}")

    checkpoint_mgr = checkpoint_utils.CheckpointManager(
        training_client=training_client,
        service_client=service_client,
        log_path=cfg.log_path,
        save_every=cfg.save_every,
        store=store,
    )

    sampling_client, _ = await save_checkpoint_and_get_sampling_client(
        training_client, checkpoint_mgr, start_batch, start_batch
    )

    for i_batch in range(start_batch, num_batches):
        lambda_t = _lambda_schedule(i_batch, cfg.lambda_init, cfg.lambda_decay_steps)
        metrics: dict[str, Any] = {
            "progress/batch": i_batch,
            "optim/lr": cfg.learning_rate,
            "progress/done_frac": (i_batch + 1) / num_batches,
            "rlsd/lambda": lambda_t,
        }

        with trace.trace_iteration(step=i_batch) as window:
            if cfg.eval_every > 0 and i_batch % cfg.eval_every == 0:
                async with trace.scope_span("run_evals"):
                    for evaluator in evaluators:
                        eval_metrics = await evaluator(sampling_client)
                        metrics.update({f"test/{k}": v for k, v in eval_metrics.items()})

            builders_P, questions_P, golden_answers_P = rlsd_dataset.get_batch(i_batch)

            async with trace.scope_span("sample"):
                trajectory_groups_raw = await asyncio.gather(
                    *[
                        asyncio.create_task(
                            do_group_rollout_and_filter_constant_reward(
                                sampling_client,
                                builder,
                                temperature=cfg.temperature,
                                max_tokens=cfg.max_tokens,
                                # Filter zero-variance groups so RLSD never
                                # divides through an all-equal advantage.
                                do_remove_constant_reward_groups=True,
                            ),
                            name=f"sample_task_{i}",
                        )
                        for i, builder in enumerate(builders_P)
                    ],
                )
            kept_indices = [i for i, tg in enumerate(trajectory_groups_raw) if tg is not None]
            trajectory_groups_P: list[TrajectoryGroup] = [
                tg for tg in trajectory_groups_raw if tg is not None
            ]
            metrics["rlsd/groups_kept"] = float(len(trajectory_groups_P))
            metrics["rlsd/groups_dropped_constant_reward"] = float(
                len(trajectory_groups_raw) - len(trajectory_groups_P)
            )

            if not trajectory_groups_P:
                logger.warning(
                    f"i_batch={i_batch}: all groups had constant rewards; skipping update"
                )
                ml_logger.log_metrics(metrics, step=i_batch)
                # Still refresh sampler so the next iteration sees current weights.
                sampling_client, _ = await save_checkpoint_and_get_sampling_client(
                    training_client, checkpoint_mgr, i_batch + 1
                )
                continue

            taglist_P = [b.logging_tags() for b in builders_P]
            kept_taglist_P = [taglist_P[i] for i in kept_indices]
            metrics.update(compute_trajectory_metrics(trajectory_groups_P, kept_taglist_P))

            async with trace.scope_span("assemble_training_data"):
                advantages_P = compute_advantages(trajectory_groups_P)
                data_D, metadata_D = assemble_training_data(trajectory_groups_P, advantages_P)

            if data_D:
                logger.info(colorize_example(data_D[0], tokenizer, key="mask"))

            # Teacher prompts only for the kept (non-constant-reward) groups.
            kept_questions_P = [questions_P[i] for i in kept_indices]
            kept_golden_P = [golden_answers_P[i] for i in kept_indices]
            teacher_prompts_P = [
                build_sdft_teacher_prompt(
                    question=q,
                    golden_answer=g,
                    renderer=renderer,
                    system_prompt=cfg.system_prompt,
                    demo_template=cfg.demo_template,
                )
                for q, g in zip(kept_questions_P, kept_golden_P)
            ]

            async with trace.scope_span("compute_rlsd_advantages"):
                rlsd_metrics = await compute_rlsd_advantages(
                    data_D,
                    metadata_D,
                    teacher_client,
                    teacher_prompts_P,
                    lambda_t=lambda_t,
                    epsilon_w=cfg.epsilon_w,
                    max_context_length=cfg.max_context_length,
                )
            metrics.update(rlsd_metrics)

            async with trace.scope_span("train"):
                await train_step(
                    data_D=data_D,
                    training_client=training_client,
                    learning_rate=cfg.learning_rate,
                    num_substeps=cfg.num_substeps,
                    loss_fn="importance_sampling",
                    metrics=metrics,
                )

            sampling_client, _ = await save_checkpoint_and_get_sampling_client(
                training_client, checkpoint_mgr, i_batch + 1
            )

            # Optional teacher hard-sync. With the default
            # cfg.teacher_sync_every=None this block is a no-op (static teacher).
            if cfg.teacher_sync_every and (i_batch + 1) % cfg.teacher_sync_every == 0:
                sync_name = f"teacher_sync_{i_batch + 1}"
                sync_future = await training_client.save_weights_for_sampler_async(sync_name)
                sync_result = await sync_future.result_async()
                teacher_client = service_client.create_sampling_client(
                    base_model=cfg.model_name, model_path=sync_result.path
                )
                logger.info(f"Synced teacher weights at step {i_batch + 1}")

        metrics.update(window.get_timing_metrics())
        window.save_timing(i_batch, store=store)
        ml_logger.log_metrics(metrics, step=i_batch)

    if start_batch < num_batches:
        await checkpoint_mgr.save_final_async(loop_state={"batch": num_batches})

    ml_logger.close()
    logger.info("RLSD training completed successfully")
