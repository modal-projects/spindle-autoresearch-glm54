"""Score-centered and plain importance-sampling GRPO trainer for SEC filing search.

Uses the stock Tinker SDK (`--model`, `--base-url` / `TINKER_BASE_URL`, `TINKER_API_KEY`) with:
- `--loss score_centered` (`top_k=64`, captured sampling support, zero router replay) or
  `--loss importance_sampling` (plain stock Tinker baseline)
- Fixed global Dr. GRPO gradient denominator (`groups * group_size * ref_action_tokens`)
- Whole-episode concurrency cap (`--max-parallel`) to preserve sampler prefix caching
- Single-datum prefix-preserving multi-turn trajectory packing
- Stop-immediately-on-`finish` tool loop and optional Modal launcher
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import os
import random
import shlex
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tinker
from numpy.typing import ArrayLike
from tinker import types

from eval import (
    GlmPromptRenderer,
    RewardConfig,
    SamplerLike,
    TrajectoryResult,
    TurnRecord,
    derive_sample_seed,
    run_single_episode,
)
from retrieval import (
    DEFAULT_WORKERS,
    CorpusIndex,
    HarnessConfig,
    QueryExample,
    create_retrieval_pool,
    load_examples,
)

try:
    import modal
except ImportError:  # Modal is optional; `python train.py` runs anywhere.
    modal = None

try:
    import spindle
except ImportError:  # Only --loss score_centered requires the optional modal-spindle client.
    spindle = None

LossMode = Literal["score_centered", "importance_sampling"]

DEFAULT_REF_ACTION_TOKENS = 3_000
DEFAULT_MAX_CHUNK_TOKENS = 49_152
DEFAULT_MAX_CHUNK_CAPTURE_BYTES = 200 * 1024 * 1024
DEFAULT_MAX_CHUNK_DATUMS = 4


@dataclass(frozen=True)
class TrainConfig:
    model: str
    data_dir: Path
    output_dir: Path
    tokenizer: str | None = None
    base_url: str | None = None
    loss: LossMode = "score_centered"
    harness: Literal["v1", "v2"] = "v1"
    updates: int = 16
    groups: int = 16
    group_size: int = 8
    ref_action_tokens: int = DEFAULT_REF_ACTION_TOKENS
    lr: float = 1e-4
    grad_clip_norm: float = 1.0
    rank: int = 32
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 64
    max_turns: int = 40
    max_tool_calls: int = 128
    max_trajectory_tokens: int = 49_152
    max_generation_tokens: int = 2_048
    max_parallel: int = 16
    workers: int = DEFAULT_WORKERS
    seed: int = 42
    save_every: int = 4


# ---------------------------------------------------------------------------
# Schedule, Dr. GRPO fixed-denominator advantages, packing, and chunking
# ---------------------------------------------------------------------------


def sec_train_order(examples: Sequence[QueryExample], seed: int) -> list[QueryExample]:
    """Weighted round-robin schedule across 3/5/7-fact pools preserving natural mix."""
    buckets: dict[int, list[QueryExample]] = {}
    for ex in examples:
        buckets.setdefault(len(ex.fact_groups), []).append(ex)
    for idx, fc in enumerate(sorted(buckets)):
        random.Random(seed + idx).shuffle(buckets[fc])

    sizes = {fc: len(items) for fc, items in buckets.items() if items}
    remaining = dict(sizes)
    ordered: list[QueryExample] = []
    while remaining:
        fc = max(sorted(remaining), key=lambda c: remaining[c] / sizes[c])
        ordered.append(buckets[fc].pop())
        remaining[fc] -= 1
        if remaining[fc] == 0:
            del remaining[fc]
    return ordered


def _tensor(values: ArrayLike, dtype: type[np.generic]) -> types.TensorData:
    return types.TensorData.from_numpy(np.asarray(values, dtype=dtype))


def validate_turn_records(
    turns: Sequence[TurnRecord], *, require_sampling_support: bool = False
) -> None:
    """Validate exact prefix continuity, nonempty spans, finite logprobs, and sampling supports."""
    if not turns:
        raise ValueError("Cannot pack an empty trajectory")
    running_len = 0
    for idx, turn in enumerate(turns):
        n_delta = len(turn.delta_prompt_tokens)
        n_gen = len(turn.gen_tokens)
        if idx == 0:
            if turn.prompt_offset != 0:
                raise ValueError(f"Turn 0 prompt_offset must be 0, got {turn.prompt_offset}")
            if n_delta <= 0:
                raise ValueError("Initial prompt must be nonempty")
        else:
            if turn.prompt_offset != running_len:
                raise ValueError(
                    f"Prefix break at turn {idx}: expected offset {running_len}, got {turn.prompt_offset}"
                )
            if n_delta <= 0:
                raise ValueError(f"Turn {idx} delta_prompt_tokens must be positive")
        if n_gen <= 0:
            raise ValueError(f"Turn {idx} has empty completion")
        if turn.gen_logprobs is None or len(turn.gen_logprobs) != n_gen:
            raise ValueError(f"Turn {idx} gen_logprobs length mismatch")
        for pos, lp in enumerate(turn.gen_logprobs):
            if lp is None or isinstance(lp, bool) or not math.isfinite(float(lp)):
                raise ValueError(f"Turn {idx} nonfinite logprob at pos {pos}: {lp!r}")
        if require_sampling_support:
            sup = turn.sampling_support
            if sup is None:
                raise ValueError(f"Turn {idx} missing sampling_support required for score_centered")
            if (
                len(sup.offsets) != n_gen + 1
                or sup.offsets[0] != 0
                or sup.offsets[-1] != len(sup.ids)
                or len(sup.logprobs) != len(sup.ids)
            ):
                raise ValueError(f"Turn {idx} sampling_support shape mismatch")
            if any(b <= a for a, b in itertools.pairwise(sup.offsets)):
                raise ValueError(f"Turn {idx} sampling_support has empty or decreasing row")
            if any(tok_id < 0 for tok_id in sup.ids):
                raise ValueError(f"Turn {idx} sampling_support contains negative token ID")
            if any(
                isinstance(lp, bool) or not math.isfinite(float(lp)) or float(lp) > 0.0
                for lp in sup.logprobs
            ):
                raise ValueError(f"Turn {idx} sampling_support contains invalid logprobs")
        running_len += n_delta + n_gen


def pack_trajectory(
    turns: Sequence[TurnRecord],
    *,
    advantage: float,
    include_sampling_support: bool = False,
    include_loss_weights: bool = False,
) -> tuple[types.Datum, list[float], np.ndarray]:
    """Pack an entire multi-turn episode into ONE validated prefix-preserving `tinker.Datum`."""
    if not math.isfinite(float(advantage)):
        raise ValueError(f"Advantage must be finite, got {advantage!r}")
    validate_turn_records(turns, require_sampling_support=include_sampling_support)

    full_tokens: list[int] = []
    logprobs: list[float] = []
    mask: list[bool] = []
    support_ids: list[int] = []
    support_logprobs: list[float] = []
    row_sizes: list[int] = []

    for turn in turns:
        n_delta = len(turn.delta_prompt_tokens)
        full_tokens.extend(int(x) for x in turn.delta_prompt_tokens)
        logprobs.extend([0.0] * n_delta)
        mask.extend([False] * n_delta)
        row_sizes.extend([0] * n_delta)

        full_tokens.extend(int(x) for x in turn.gen_tokens)
        assert turn.gen_logprobs is not None
        logprobs.extend(float(x) for x in turn.gen_logprobs)
        mask.extend([True] * len(turn.gen_tokens))

        if include_sampling_support:
            assert turn.sampling_support is not None
            support_ids.extend(int(x) for x in turn.sampling_support.ids)
            support_logprobs.extend(float(x) for x in turn.sampling_support.logprobs)
            row_sizes.extend(b - a for a, b in itertools.pairwise(turn.sampling_support.offsets))

    if len(full_tokens) <= 1:
        raise ValueError("Packed trajectory must have at least one shifted target token")

    keep_mask = np.asarray(mask[1:], dtype=bool)
    loss_fn_inputs: dict[str, types.TensorData] = {
        "target_tokens": _tensor(full_tokens[1:], np.int64),
        "logprobs": _tensor(logprobs[1:], np.float32),
        "advantages": _tensor(
            [float(advantage) if m else 0.0 for m in mask[1:]],
            np.float32,
        ),
    }
    if include_loss_weights or include_sampling_support:
        loss_fn_inputs["weights"] = _tensor(keep_mask, np.float32)
    if include_sampling_support:
        loss_fn_inputs["sampling_mask_ids"] = _tensor(support_ids, np.int64)
        loss_fn_inputs["sampling_mask_offsets"] = _tensor(
            np.concatenate(([0], np.cumsum(row_sizes[1:], dtype=np.int64))),
            np.int64,
        )
        loss_fn_inputs["sampling_mask_logprobs"] = _tensor(support_logprobs, np.float32)

    datum = types.Datum(
        model_input=types.ModelInput.from_ints(full_tokens[:-1]),
        loss_fn_inputs=loss_fn_inputs,
    )
    gen_lps = [lp for lp, m in zip(logprobs[1:], mask[1:], strict=True) if m]
    return datum, gen_lps, keep_mask


def _is_valid_trajectory(traj: TrajectoryResult, *, require_sampling_support: bool) -> bool:
    if not traj.turns or not math.isfinite(float(traj.reward)):
        return False
    try:
        validate_turn_records(traj.turns, require_sampling_support=require_sampling_support)
    except ValueError:
        return False
    return True


def compute_dr_grpo_groups(
    groups: Sequence[Sequence[TrajectoryResult]],
    *,
    scheduled_groups: int | None = None,
    group_size: int | None = None,
    ref_action_tokens: int = DEFAULT_REF_ACTION_TOKENS,
    require_complete_groups: bool = True,
    require_sampling_support: bool = False,
) -> tuple[list[tuple[TrajectoryResult, float]], dict[str, float]]:
    """Center group rewards without std scaling and divide by one fixed global denominator.

    Global denominator = scheduled_groups * group_size * ref_action_tokens, invariant to dropped
    constant-reward groups and forward-backward chunk splitting.
    """
    sched = len(groups) if scheduled_groups is None else int(scheduled_groups)
    g_size = (len(groups[0]) if groups else 0) if group_size is None else int(group_size)
    if sched <= 0 or g_size <= 0 or ref_action_tokens <= 0:
        raise ValueError("scheduled_groups, group_size, and ref_action_tokens must be positive")
    global_denom = float(sched * g_size * ref_action_tokens)

    all_valid: list[TrajectoryResult] = []
    kept: list[tuple[TrajectoryResult, float]] = []
    dropped_const = 0

    for idx, group in enumerate(groups):
        valid = [
            t
            for t in group
            if _is_valid_trajectory(t, require_sampling_support=require_sampling_support)
        ]
        if len(valid) != g_size or len(group) != g_size:
            if require_complete_groups:
                raise ValueError(
                    f"Group {idx} incomplete/invalid: {len(valid)}/{g_size} valid trajectories"
                )
            if not valid:
                continue
        all_valid.extend(valid)
        rewards = [float(t.reward) for t in valid]
        if max(rewards) - min(rewards) < 1e-8:
            dropped_const += 1
            continue
        mean_r = sum(rewards) / len(rewards)
        for traj in valid:
            kept.append((traj, (float(traj.reward) - mean_r) / global_denom))

    metrics = {
        "global_denom": global_denom,
        "groups_total": float(len(groups)),
        "groups_dropped_constant": float(dropped_const),
        "trajectories_total": float(len(all_valid)),
        "trajectories_kept": float(len(kept)),
        "mean_reward": float(np.mean([t.reward for t in all_valid])) if all_valid else 0.0,
        "mean_f4": float(np.mean([t.metrics.get("f4", 0.0) for t in all_valid]))
        if all_valid
        else 0.0,
        "mean_surprisal": (
            float(np.mean([t.metrics.get("sample_surprisal", 0.0) for t in all_valid]))
            if all_valid
            else 0.0
        ),
        "overflow_rate": (
            float(np.mean([t.stop_reason == "context_overflow" for t in all_valid]))
            if all_valid
            else 0.0
        ),
    }
    return kept, metrics


def estimate_support_capture_bytes(traj: TrajectoryResult, *, top_k: int = 64) -> int:
    """Estimate top-k sampling support payload bytes fetched for one score_centered datum."""
    per_sampled = max(1, int(top_k)) * 12 + 16
    return sum(
        len(t.gen_tokens) * per_sampled + (t.prompt_offset + len(t.delta_prompt_tokens)) * 8
        for t in traj.turns
    )


def plan_forward_backward_chunks(
    datum_lengths: Sequence[int],
    datum_capture_bytes: Sequence[int],
    *,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    max_chunk_capture_bytes: int = DEFAULT_MAX_CHUNK_CAPTURE_BYTES,
    max_chunk_datums: int = DEFAULT_MAX_CHUNK_DATUMS,
) -> list[list[int]]:
    """Partition datums into RPC-safe chunks bounded by token count, capture bytes, and count."""
    if len(datum_lengths) != len(datum_capture_bytes):
        raise ValueError("datum_lengths and datum_capture_bytes must have identical length")
    if max_chunk_tokens <= 0 or max_chunk_capture_bytes <= 0 or max_chunk_datums <= 0:
        raise ValueError("Chunk bounds must be strictly positive")
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_toks = 0
    cur_bytes = 0
    for idx, (toks, cap_b) in enumerate(zip(datum_lengths, datum_capture_bytes, strict=True)):
        if cur and (
            cur_toks + toks > max_chunk_tokens
            or cur_bytes + cap_b > max_chunk_capture_bytes
            or len(cur) >= max_chunk_datums
        ):
            chunks.append(cur)
            cur, cur_toks, cur_bytes = [], 0, 0
        cur.append(idx)
        cur_toks += toks
        cur_bytes += cap_b
    if cur:
        chunks.append(cur)
    return chunks


def compute_sampler_trainer_kl(
    sampled_lps_list: Sequence[Sequence[float]],
    trainer_lps_list: Sequence[np.ndarray],
    keep_masks: Sequence[np.ndarray],
) -> float:
    """Mean 0.5 * (trainer_lp - sampler_lp)^2 across all trained tokens."""
    if not sampled_lps_list:
        raise ValueError("Cannot compute KL over an empty batch")
    diffs: list[np.ndarray] = []
    for s_lps, t_full, mask in zip(sampled_lps_list, trainer_lps_list, keep_masks, strict=True):
        m = np.asarray(mask, dtype=bool)
        t_arr = np.asarray(t_full, dtype=np.float64)[m]
        s_arr = np.asarray(s_lps, dtype=np.float64)
        if t_arr.size != s_arr.size or not np.isfinite(t_arr).all() or not np.isfinite(s_arr).all():
            raise ValueError("Misaligned or nonfinite logprobs in KL computation")
        diffs.append(t_arr - s_arr)
    flat = np.concatenate(diffs)
    return float(0.5 * np.mean(flat * flat))


# ---------------------------------------------------------------------------
# Stock Tinker SDK training loop
# ---------------------------------------------------------------------------


def _extract_logprobs(fb_result: types.ForwardBackwardOutput, idx: int) -> np.ndarray:
    out = fb_result.loss_fn_outputs[idx]["logprobs"]
    if hasattr(out, "to_numpy"):
        return np.asarray(out.to_numpy(), dtype=np.float64)
    vals = out.data if hasattr(out, "data") else list(out)
    return np.asarray(vals, dtype=np.float64)


async def _await_tinker(obj: object, *, timeout_s: float = 1_800.0) -> object:
    target: Any = obj
    if hasattr(target, "result_async"):
        return await asyncio.wait_for(target.result_async(), timeout=timeout_s)
    if hasattr(target, "result") and callable(target.result):
        return await asyncio.to_thread(target.result, timeout_s)
    if asyncio.iscoroutine(target) or isinstance(target, asyncio.Future):
        awaited = await asyncio.wait_for(target, timeout=timeout_s)
        if hasattr(awaited, "result_async") or (
            hasattr(awaited, "result") and callable(awaited.result)
        ):
            return await _await_tinker(awaited, timeout_s=timeout_s)
        return awaited
    return target


class ReplaySamplingClient:
    """SamplingClient wrapper requesting top-k support capture via `spindle.sample_with_replay`."""

    def __init__(self, client: object, sample_with_replay_fn: Callable[..., object]) -> None:
        self._client = client
        self._sample_with_replay = sample_with_replay_fn

    def sample(
        self,
        *,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> object:
        return self._sample_with_replay(
            self._client,
            prompt,
            sampling_params=sampling_params,
            num_samples=num_samples,
            return_sampling_probabilities=True,
        )


def _require_spindle_replay() -> Callable[..., object]:
    replay_fn = getattr(spindle, "sample_with_replay", None) if spindle is not None else None
    if replay_fn is None:
        raise RuntimeError(
            "score_centered capture requires modal-spindle>=0.1.9 with spindle.sample_with_replay; "
            "install with `uv sync --extra score-centered` or use --loss importance_sampling"
        )
    return replay_fn


async def _make_rollout_sampler(
    service: tinker.ServiceClient, *, sampler_path: str, loss: LossMode
) -> SamplerLike:
    if loss == "score_centered":
        replay_fn = _require_spindle_replay()
        client: Any = await _await_tinker(
            service.create_sampling_client_async(model_path=sampler_path)
        )
        return ReplaySamplingClient(client, replay_fn)
    client = await _await_tinker(service.create_sampling_client_async(model_path=sampler_path))
    return client


async def run_training(cfg: TrainConfig) -> dict[str, Any]:
    if cfg.loss == "score_centered":
        _require_spindle_replay()
    # transformers is imported lazily so lightweight CPU tests do not require HF model caches.
    from transformers import AutoTokenizer

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2, default=str) + "\n", encoding="utf-8"
    )

    examples = sec_train_order(load_examples(cfg.data_dir, "train"), cfg.seed)
    index = CorpusIndex(cfg.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer or cfg.model)
    renderer = GlmPromptRenderer(tokenizer, reasoning_effort="low")
    harness = HarnessConfig(
        max_turns=cfg.max_turns,
        max_tool_calls=cfg.max_tool_calls,
        max_trajectory_tokens=cfg.max_trajectory_tokens,
        max_generation_tokens=cfg.max_generation_tokens,
        filing_tools=(cfg.harness == "v2"),
    )

    url = cfg.base_url or os.environ.get("TINKER_BASE_URL")
    service = tinker.ServiceClient(base_url=url) if url else tinker.ServiceClient()
    trainer = await _await_tinker(
        service.create_lora_training_client_async(
            base_model=cfg.model,
            rank=cfg.rank,
            seed=cfg.seed,
            train_attn=True,
            train_mlp=True,
            train_unembed=False,
        )
    )
    run_id = uuid.uuid4().hex[:8]
    init_saved = await _await_tinker(
        await trainer.save_weights_for_sampler_async(name=f"sec-{cfg.loss}-{run_id}-u0000")
    )
    sampler_path = str(init_saved.path)
    use_support = cfg.loss == "score_centered"
    loss_cfg = {"sampling_temperature": cfg.temperature} if use_support else None

    episode_sem = asyncio.Semaphore(cfg.max_parallel)
    pool = create_retrieval_pool(cfg.data_dir, workers=cfg.workers)
    metrics_path = cfg.output_dir / "metrics.jsonl"
    ckpts_path = cfg.output_dir / "checkpoints.jsonl"

    try:
        for update in range(1, cfg.updates + 1):
            t0 = time.perf_counter()
            offset = ((update - 1) * cfg.groups) % len(examples)
            batch_examples = [examples[(offset + i) % len(examples)] for i in range(cfg.groups)]
            sampler = await _make_rollout_sampler(service, sampler_path=sampler_path, loss=cfg.loss)

            async def rollout_one(
                g_idx: int,
                d_idx: int,
                ex: QueryExample,
                *,
                step_idx: int = update - 1,
                active_sampler: SamplerLike = sampler,
            ) -> TrajectoryResult:
                async with episode_sem:
                    return await run_single_episode(
                        example=ex,
                        index=index,
                        renderer=renderer,
                        sampling_client=active_sampler,
                        harness=harness,
                        reward_cfg=RewardConfig(beta=4.0, penalize_empty_finish=True),
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        top_k=cfg.top_k,
                        turn_seed_fn=lambda t: derive_sample_seed(
                            cfg.seed, step_idx, g_idx, d_idx, t
                        ),
                        require_sampling_support=use_support,
                        retrieval_pool=pool,
                    )

            group_tasks = [
                asyncio.gather(*(rollout_one(g, d, ex) for d in range(cfg.group_size)))
                for g, ex in enumerate(batch_examples)
            ]
            groups = [list(g) for g in await asyncio.gather(*group_tasks)]
            kept, batch_metrics = compute_dr_grpo_groups(
                groups,
                scheduled_groups=cfg.groups,
                group_size=cfg.group_size,
                ref_action_tokens=cfg.ref_action_tokens,
                require_complete_groups=True,
                require_sampling_support=use_support,
            )

            datums: list[types.Datum] = []
            sampled_lps: list[list[float]] = []
            keep_masks: list[np.ndarray] = []
            capture_bytes: list[int] = []
            for traj, adv in kept:
                datum, gen_lps, mask = pack_trajectory(
                    traj.turns,
                    advantage=adv,
                    include_sampling_support=use_support,
                    include_loss_weights=use_support,
                )
                datums.append(datum)
                sampled_lps.append(gen_lps)
                keep_masks.append(mask)
                capture_bytes.append(
                    estimate_support_capture_bytes(traj, top_k=cfg.top_k) if use_support else 0
                )

            trainer_lps: list[np.ndarray] = []
            if datums:
                chunks = plan_forward_backward_chunks(
                    [int(d.model_input.length) for d in datums], capture_bytes
                )
                for idxs in chunks:
                    sub_datums = [datums[i] for i in idxs]
                    fb_fut = await trainer.forward_backward_async(
                        sub_datums, loss_fn=cfg.loss, loss_fn_config=loss_cfg
                    )
                    fb_res = await _await_tinker(fb_fut)
                    for local_i in range(len(sub_datums)):
                        trainer_lps.append(_extract_logprobs(fb_res, local_i))

                opt_res = await _await_tinker(
                    await trainer.optim_step_async(
                        tinker.AdamParams(learning_rate=cfg.lr, grad_clip_norm=cfg.grad_clip_norm)
                    )
                )
                grad_norm = float(opt_res.metrics.get("grad_norm:mean", 0.0))
                kl_val = compute_sampler_trainer_kl(sampled_lps, trainer_lps, keep_masks)
            else:
                grad_norm, kl_val = 0.0, 0.0

            saved_samp = await _await_tinker(
                await trainer.save_weights_for_sampler_async(
                    name=f"sec-{cfg.loss}-{run_id}-u{update:04d}"
                )
            )
            sampler_path = str(saved_samp.path)
            state_path = ""
            if update % cfg.save_every == 0 or update == cfg.updates:
                saved_state = await _await_tinker(
                    await trainer.save_state_async(
                        name=f"sec-{cfg.loss}-{run_id}-state-u{update:04d}"
                    )
                )
                state_path = str(saved_state.path)
                with ckpts_path.open("a", encoding="utf-8") as cf:
                    cf.write(
                        json.dumps(
                            {
                                "update": update,
                                "sampler_path": sampler_path,
                                "state_path": state_path,
                            }
                        )
                        + "\n"
                    )

            row = {
                "update": update,
                **batch_metrics,
                "kl_sample_train": kl_val,
                "grad_norm": grad_norm,
                "step_seconds": round(time.perf_counter() - t0, 2),
                "sampler_path": sampler_path,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")
            print(
                f"[u{update:02d}/{cfg.updates}] f4={row['mean_f4']:.3f} "
                f"surp={row['mean_surprisal']:.3f} kl={kl_val:.4f} ovf={row['overflow_rate']:.2f}",
                flush=True,
            )
    finally:
        pool.shutdown()

    summary = {"updates": cfg.updates, "final_sampler_path": sampler_path, "loss": cfg.loss}
    (cfg.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train GLM-5.4 SEC filing search agent with GRPO.")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Hugging Face tokenizer ID or path (defaults to --model; pass when --model is a server alias).",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--loss", choices=["score_centered", "importance_sampling"], default="score_centered"
    )
    parser.add_argument("--harness", choices=["v1", "v2"], default="v1")
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--ref-action-tokens", type=int, default=DEFAULT_REF_ACTION_TOKENS)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-tool-calls", type=int, default=128)
    parser.add_argument("--max-trajectory-tokens", type=int, default=49_152)
    parser.add_argument("--max-generation-tokens", type=int, default=2_048)
    parser.add_argument("--max-parallel", type=int, default=16)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=4)
    ns = parser.parse_args(argv)
    return TrainConfig(**vars(ns))


def main(argv: Sequence[str] | None = None) -> None:
    cfg = parse_args(argv)
    result = asyncio.run(run_training(cfg))
    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# Optional Modal CPU driver launcher (parameterized via env vars, zero secrets)
# ---------------------------------------------------------------------------

if modal is not None:
    _VOL_NAME = os.environ.get("SEC_SEARCH_MODAL_VOLUME", "sec-search-rl")
    _SECRET_NAME = os.environ.get("SEC_SEARCH_MODAL_SECRET", "tinker")
    app = modal.App("sec-search-rl")
    _volume = modal.Volume.from_name(_VOL_NAME, create_if_missing=True)
    _image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .uv_pip_install(
            "httpx>=0.28",
            "numpy>=2.0",
            "regex>=2024.0",
            "tinker>=0.26.0",
            "transformers>=4.45",
            "modal-spindle @ git+https://github.com/modal-projects/spindle.git@v0.1.9",
        )
        .add_local_python_source("retrieval", "eval", "train")
    )

    @app.function(
        image=_image,
        volumes={"/data": _volume},
        secrets=[modal.Secret.from_name(_SECRET_NAME)],
        cpu=24,
        memory=65_536,
        timeout=86_400,
    )
    def run_remote(args: str) -> dict[str, Any]:
        cfg = parse_args(shlex.split(args))
        result = asyncio.run(run_training(cfg))
        _volume.commit()
        return result

    @app.local_entrypoint()
    def modal_main(args: str) -> None:
        print(json.dumps(run_remote.remote(args), indent=2))


if __name__ == "__main__":
    main()
