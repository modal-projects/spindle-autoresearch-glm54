"""Score-centered GRPO trainer for single-turn and multi-turn profiler-guided GPU kernel RL.

Supports:
  - Arm 1 (`arm1_single_turn`): single-turn LOO GRPO (16 draws/problem x 1 turn).
  - Arm 2 (`arm2_multiturn_roofline`): 4-turn roofline-guided RL from base (4 trajs x 4 turns).
  - Arm 3 (`arm3_rft_multiturn_rl`): 4-turn roofline-guided RL from `--init-state-path`.
  - Arm 4 (`arm4_b200_native_rl`): Blackwell B200-native 4-turn roofline-guided RL.

Uses the stock Tinker SDK (`--base-url` / `TINKER_BASE_URL`, `TINKER_API_KEY`, `--model`) with
`score_centered` stability (`top_k=64`, `temperature=1.0`, `top_p=1.0`), DAPO dynamic sampling,
a fixed global loss denominator, an episode-level concurrency cap, and single-datum
prefix-preserving multi-turn trajectory packing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time
import traceback
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import httpx
import tinker
from tinker import types

from tasks import (
    build_nonrepeating_schedule,
    format_primary_shape_spec,
    load_split,
    training_candidates,
)
from verifier import (
    FeedbackMode,
    build_verify_job,
    kernel_reward,
    render_feedback,
    verify_candidate,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

StabilityRegime = Literal["none", "score_centering"]
ArmName = Literal[
    "arm1_single_turn",
    "arm2_multiturn_roofline",
    "arm3_rft_multiturn_rl",
    "arm4_b200_native_rl",
]

SCORE_CENTERING_TOP_K = 64
CALL_TIMEOUT_S = 3600
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
STOP_REGEX = re.compile(
    r"(\s*<\|(?:user|observation|endoftext|assistant|system|im_end|eot_id)\|>)+\s*$"
)

GPU_SPECS: dict[str, str] = {
    "H100": "NVIDIA H100 80GB SXM (sm_90, 3.35 TB/s HBM3, 50 MB L2, 132 SMs, 228 KB shared mem/SM)",
    "B200": "NVIDIA B200 180GB (sm_100, 8.0 TB/s HBM3e, 126 MB L2, 148 SMs, 228 KB shared mem/SM)",
}

TIER_RULES: dict[str, str] = {
    "strict": (
        "Inside forward() PyTorch may only be used for allocation, views and copies "
        "(torch.empty/empty_like/zeros, view/reshape/permute/transpose/contiguous/cat, .to()). "
        "Every arithmetic op, reduction, matmul, gather/scatter, sort/top-k and activation "
        "must run in your own @triton.jit kernels."
    ),
    "hybrid": (
        "Inside forward() you may call PyTorch GEMM/convolution/RNN ops (torch.mm/matmul/addmm/bmm, "
        "F.linear, F.conv*/conv_transpose*, nn.Linear/nn.Conv*/nn.LSTM/nn.GRU) plus allocation, "
        "view and copy ops. Every other op must run in your own @triton.jit kernels."
    ),
}


# ------------------------------------------------------------------ Prompting & chat helpers
@dataclass(frozen=True)
class ParsedResponse:
    reasoning: str
    content: str
    thinking_complete: bool


def task_prompt(task: Mapping[str, Any], gpu: str = "H100") -> str:
    """Build the Turn-1 Triton kernel engineering prompt for a task and target GPU."""
    gpu_desc = GPU_SPECS.get(gpu.upper(), gpu)
    tier = str(task.get("tier", "strict"))
    shape_note = format_primary_shape_spec(task)
    shape_block = f"\n{shape_note}\n" if shape_note else ""
    code = str(task["code"]).strip()
    return f"""You are an expert GPU kernel engineer. Write a faster drop-in replacement for the PyTorch module below using your own Triton kernels.

Target: {gpu_desc}; PyTorch 2.9, Triton 3.5, CUDA 12.8.
{shape_block}
Reference architecture:
```python
{code}
```

Rules. An automated verifier enforces all of them; any violation scores zero.
1. Define `class ModelNew(nn.Module)` whose constructor takes the same arguments as `Model` and whose forward() takes the same inputs and returns the same outputs. Create parameters and submodules in the same order and the same way as `Model`, because both are built after the same seed and must hold identical weights (including randomized normalization affine weights).
2. Triton only: every forward() call must launch at least one of your own @triton.jit kernels. CUDA C++ / load_inline is not accepted.
3. {TIER_RULES[tier]}
4. Numerics: keep the reference dtypes. For float32 problems accumulate in float32 without TF32 (pass input_precision="ieee" to tl.dot on float32 inputs). Outputs are checked against the reference and a float64 ground truth.
5. Handle any input sizes. Held-out input shapes (sizes withheld) are also verified. Do not hard-code sizes.
6. Return newly allocated output tensors each call without mutating inputs or caching across calls.
7. Not allowed: torch.compile, inductor, TorchScript, CUDA graphs, extra CUDA streams, monkeypatching, RNG reseeding, or imports outside torch, triton, math, typing, functools, dataclasses, itertools, collections, numbers and enum.
8. Speed is median device-synchronized wall time with fresh inputs and L2 flush, compared against PyTorch eager and torch.compile(mode="max-autotune-no-cudagraphs") (5% margin required).

Keep your reasoning short. Reply with exactly one complete ```python code block containing the whole module (imports, kernels and ModelNew) and no other text."""


def parse_response(text: str, *, prompt_includes_think: bool = False) -> ParsedResponse:
    """Split optional `<think>...</think>` reasoning from visible assistant output."""
    cleaned = text.strip()
    has_open = cleaned.startswith(THINK_OPEN)
    if has_open:
        cleaned = cleaned.removeprefix(THINK_OPEN)
    if has_open or prompt_includes_think:
        reasoning, boundary, output = cleaned.partition(THINK_CLOSE)
        if not boundary:
            return ParsedResponse(reasoning=cleaned, content="", thinking_complete=False)
    else:
        reasoning, output = "", cleaned
    visible = STOP_REGEX.sub("", output).strip()
    return ParsedResponse(reasoning=reasoning, content=visible, thinking_complete=True)


def extract_code(visible: str) -> str | None:
    """Extract the last fenced Python block containing `ModelNew` (or the last block if none)."""
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", visible, flags=re.DOTALL)
    if not blocks:
        return None
    preferred = [b for b in blocks if "ModelNew" in b]
    chosen = (preferred or blocks)[-1].strip()
    return chosen + "\n" if chosen else None


def render_chat(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, str]],
    *,
    reasoning_effort: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    conversation = [dict(m) for m in messages]
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    try:
        return str(tokenizer.apply_chat_template(conversation, **kwargs))
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        return str(tokenizer.apply_chat_template(conversation, **kwargs))


def encode_chat(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, str]],
    *,
    reasoning_effort: str | None = None,
) -> list[int]:
    rendered = render_chat(
        tokenizer,
        messages,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=True,
    )
    return [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]


def extend_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt_tokens: Sequence[int],
    sampled_tokens: Sequence[int],
    followups: Sequence[Mapping[str, str]],
    *,
    reasoning_effort: str | None = None,
) -> list[int]:
    """Append only the new template suffix while keeping every sampled token ID intact."""
    if not prompt_tokens or not sampled_tokens or not followups:
        raise ValueError("Expected nonempty prompt, sampled completion, and follow-up")
    assistant = {"role": "assistant", "content": ""}
    prefix = render_chat(
        tokenizer,
        [assistant],
        reasoning_effort=reasoning_effort,
        add_generation_prompt=False,
    )
    full = render_chat(
        tokenizer,
        [assistant, *followups],
        reasoning_effort=reasoning_effort,
        add_generation_prompt=True,
    )
    if not full.startswith(prefix):
        raise ValueError("Chat template rewrote the assistant prefix; cannot preserve prefix")
    suffix_ids = [int(t) for t in tokenizer.encode(full[len(prefix) :], add_special_tokens=False)]
    sampled = [int(t) for t in sampled_tokens]
    # Avoid duplicating a turn-boundary stop token if the sampler stopped on the same token.
    if suffix_ids and sampled[-1] == suffix_ids[0]:
        suffix_ids = suffix_ids[1:]
    return [*map(int, prompt_tokens), *sampled, *suffix_ids]


def cap_feedback(tokenizer: PreTrainedTokenizerBase, text: str, max_tokens: int) -> str:
    """Cap feedback text to `max_tokens` while keeping the closing code-block instruction."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    tail = (
        "\n[report truncated]\n"
        "Reply with one complete ```python code block containing the whole module."
    )
    tail_len = len(tokenizer.encode(tail, add_special_tokens=False))
    keep = max(32, max_tokens - tail_len - 4)
    return str(tokenizer.decode(ids[:keep], skip_special_tokens=False)) + tail


def format_turn_feedback(
    res: Mapping[str, Any] | None,
    *,
    turn: int,
    n_turns: int,
    gpu: str,
    feedback_mode: FeedbackMode,
    code_found: bool,
    truncated: bool,
    completion_tokens: int,
) -> str:
    """Format turn-level verifier feedback in `roofline` or `timing_only` mode."""
    if not code_found:
        note = f"Your reply was cut off at {completion_tokens} tokens. " if truncated else ""
        return (
            f"Turn {turn} of {n_turns} ({gpu}): {note}"
            "No complete ```python code block containing `class ModelNew` was found.\n"
            "Reply with one complete ```python block containing the whole module."
        )
    prefix = f"Turn {turn} of {n_turns} ({gpu}):\n"
    if truncated:
        prefix += f"Note: your previous reply hit the {completion_tokens}-token limit.\n"
    return prefix + render_feedback(res or {}, feedback_mode=feedback_mode)


# ------------------------------------------------------------------ Advantages, DAPO & packing
def _validate_finite(values: Sequence[float]) -> None:
    if not values or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise ValueError("Missing or non-finite reward values")


def loo(values: Sequence[float]) -> list[float]:
    """Leave-one-out centered advantages: x_i - mean_{j != i} x_j; zero for singletons."""
    _validate_finite(values)
    n = len(values)
    if n < 2:
        return [0.0] * n
    total = float(sum(values))
    return [float(v) - (total - float(v)) / (n - 1) for v in values]


def credit_to_go(
    rewards: Sequence[float],
    n_turns: int,
    *,
    gamma: float = 1.0,
    regress_penalty: float = 0.0,
) -> list[float]:
    """Turn-level credit-to-go G_t = sum_{t' >= t} gamma^(t'-t) * delta_{t'}.

    With gamma=1, regress_penalty=0: G_t = B_T - B_{t-1}, telescoping to best-of-trajectory
    reward at turn 1 and zero after the best kernel has already been found.
    """
    b_prev = 0.0
    deltas: list[float] = []
    for r in rewards:
        best = max(b_prev, float(r))
        deltas.append(best - b_prev - regress_penalty * max(0.0, b_prev - float(r)))
        b_prev = best
    deltas.extend([0.0] * max(0, n_turns - len(deltas)))
    acc = 0.0
    out: list[float] = []
    for d in reversed(deltas):
        acc = d + gamma * acc
        out.append(acc)
    return list(reversed(out))


def turn_level_advantages(
    traj_rewards: Sequence[Sequence[float]],
    n_turns: int | None = None,
    *,
    gamma: float = 1.0,
    regress_penalty: float = 0.0,
) -> list[list[float]]:
    """Compute per-turn LOO advantages over credit-to-go returns."""
    max_t = n_turns or max(len(rs) for rs in traj_rewards)
    returns = [
        credit_to_go(rs, max_t, gamma=gamma, regress_penalty=regress_penalty) for rs in traj_rewards
    ]
    by_turn = [loo([g[t] for g in returns]) for t in range(max_t)]
    return [[by_turn[t][i] for t in range(len(rs))] for i, rs in enumerate(traj_rewards)]


def arm_advantages(
    arm: str,
    traj_rewards: Sequence[Sequence[float]],
    n_turns: int,
) -> list[list[float]]:
    """Compute per-trajectory, per-turn advantages for an RL arm."""
    if arm == "arm1_single_turn":
        return [[a] for a in loo([rs[0] for rs in traj_rewards])]
    if arm == "episode_end_loo":
        returns = [max(rs) if rs else 0.0 for rs in traj_rewards]
        adv = loo(returns)
        return [[a] * len(rs) for a, rs in zip(adv, traj_rewards, strict=True)]
    if arm in (
        "arm2_multiturn_roofline",
        "arm3_rft_multiturn_rl",
        "arm4_b200_native_rl",
        "credit_to_go",
    ):
        return turn_level_advantages(traj_rewards, n_turns, gamma=1.0, regress_penalty=0.0)
    raise ValueError(f"Unknown RL arm: {arm!r}")


def group_has_signal(
    arm: str,
    traj_rewards: Sequence[Sequence[float]],
    n_turns: int,
    *,
    min_adv_abs: float = 1e-4,
) -> bool:
    """DAPO dynamic sampling predicate: drop groups with zero advantage variance."""
    if len(traj_rewards) < 2:
        return False
    adv = arm_advantages(arm, traj_rewards, n_turns)
    return max((abs(a) for row in adv for a in row), default=0.0) >= min_adv_abs


def fixed_global_denominator(planned_trajectories: int, tokens_per_trajectory: int = 1) -> int:
    """Fix the gradient normalization denominator across all updates (including zero-adv rows)."""
    if any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 1
        for n in (planned_trajectories, tokens_per_trajectory)
    ):
        raise ValueError("Trajectory count and token budget must be positive integers")
    return int(planned_trajectories) * int(tokens_per_trajectory)


@dataclass(frozen=True)
class RolloutTurn:
    prompt_tokens: Sequence[int]
    sequence: types.SampledSequence


def pack_rollout_datum(
    turns: Sequence[RolloutTurn],
    advantages: float | Sequence[float],
    *,
    stability: StabilityRegime = "score_centering",
    denominator: int = 163_840,
) -> tuple[types.Datum, list[float], list[bool], list[int]]:
    """Pack a single- or multi-turn prefix-preserving episode into ONE Tinker RL Datum.

    Returns `(datum, sampled_logprobs, target_mask, turn_of)` where `target_mask` and `turn_of`
    align with `target_tokens = tokens[1:]`. In `score_centering` mode, attaches exact
    `PromptProvenanceSpan` and `SampledProvenanceSpan` spans with cross-turn boundary carry.
    """
    if not turns or not turns[0].prompt_tokens:
        raise ValueError("Expected a nonempty rollout and first prompt")
    denom = fixed_global_denominator(denominator)
    per_turn = (
        [float(advantages)] * len(turns)
        if isinstance(advantages, (int, float))
        else [float(a) for a in advantages]
    )
    if len(per_turn) != len(turns) or not all(math.isfinite(a) for a in per_turn):
        raise ValueError("Expected one finite advantage per episode or per turn")

    tokens: list[int] = []
    logprobs: list[float] = []
    adv_vec: list[float] = []
    mask: list[bool] = []
    turn_of: list[int] = []
    input_spans: list[Any] = []
    target_spans: list[Any] = []
    seen_seq_ids: set[str] = set()

    for k, (turn, turn_adv) in enumerate(zip(turns, per_turn, strict=True)):
        prompt = [int(t) for t in turn.prompt_tokens]
        sample = turn.sequence
        offset = len(tokens)
        delta = len(prompt) - offset
        generated = len(sample.tokens)
        if delta <= 0 or prompt[:offset] != tokens:
            raise ValueError("Each prompt must strictly extend the previous prompt and completion")
        sample_lps = sample.logprobs
        if (
            not generated
            or sample_lps is None
            or len(sample_lps) != generated
            or not all(math.isfinite(lp) and lp <= 0.0 for lp in sample_lps)
        ):
            raise ValueError("Expected one finite nonpositive logprob per sampled token")

        if stability == "score_centering":
            seq_id = sample.sequence_id
            if not isinstance(seq_id, str) or not seq_id.strip() or seq_id in seen_seq_ids:
                raise ValueError(
                    "Each score_centering turn requires a distinct nonempty sequence_id"
                )
            seen_seq_ids.add(seq_id)
            carry = int(offset > 0)
            input_spans.append(
                tinker.PromptProvenanceSpan(
                    sequence_id=seq_id,
                    offset=offset - carry,
                    length=delta + carry,
                )
            )
            if generated > 1:
                input_spans.append(
                    tinker.SampledProvenanceSpan(
                        sequence_id=seq_id,
                        offset=0,
                        length=generated - 1,
                    )
                )
            start = max(1, offset)
            if len(prompt) > start:
                target_spans.append(
                    tinker.PromptProvenanceSpan(
                        sequence_id=seq_id,
                        offset=start,
                        length=len(prompt) - start,
                    )
                )
            target_spans.append(
                tinker.SampledProvenanceSpan(
                    sequence_id=seq_id,
                    offset=0,
                    length=generated,
                )
            )

        tokens.extend(prompt[offset:])
        tokens.extend(int(t) for t in sample.tokens)
        logprobs.extend([0.0] * delta + [float(lp) for lp in sample_lps])
        adv_vec.extend([0.0] * delta + [turn_adv / denom] * generated)
        mask.extend([False] * delta + [True] * generated)
        turn_of.extend([-1] * delta + [k] * generated)

    target_mask = mask[1:]
    shifted_turn_of = turn_of[1:]
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=tokens[1:], dtype="int64"),
            "logprobs": types.TensorData(data=logprobs[1:], dtype="float32"),
            "advantages": types.TensorData(data=adv_vec[1:], dtype="float32"),
            "weights": types.TensorData(
                data=[float(keep) for keep in target_mask], dtype="float32"
            ),
        },
    )
    if stability == "score_centering":
        datum = datum.with_provenance(model_input=input_spans, loss_fn_inputs=target_spans)
    sampled_lps_flat = [lp for lp, keep in zip(logprobs, mask, strict=True) if keep]
    return datum, sampled_lps_flat, target_mask, shifted_turn_of


def kl_sample_train_v2(
    sampled_logprobs: Sequence[float],
    trained_logprobs: Sequence[float],
) -> float:
    """Mean half-squared logprob difference over aligned sampled tokens, in nats."""
    diffs = [float(t) - float(s) for s, t in zip(sampled_logprobs, trained_logprobs, strict=True)]
    if not diffs or not all(math.isfinite(d) for d in diffs):
        raise ValueError("Expected nonempty, finite, aligned logprobs")
    return statistics.fmean(0.5 * d * d for d in diffs)


class _ForwardBackwardOutputs(Protocol):
    @property
    def loss_fn_outputs(self) -> Sequence[Mapping[str, Any]]: ...


class _FutureSampleResponse(Protocol):
    def result(self, timeout: float | None = None) -> types.SampleResponse: ...


class _SamplerLike(Protocol):
    def sample(
        self,
        prompt: types.ModelInput,
        num_samples: int,
        sampling_params: types.SamplingParams,
    ) -> _FutureSampleResponse: ...


def compute_kl_diagnostics(
    meta: Sequence[Mapping[str, Any]],
    fb_result: _ForwardBackwardOutputs,
    *,
    boundary_window: int = 32,
) -> dict[str, Any]:
    """Compute overall, per-turn, and turn-boundary KL(sample || train) from forward_backward."""
    per_turn: dict[int, tuple[list[float], list[float]]] = {}
    after_b: tuple[list[float], list[float]] = ([], [])
    before_b: tuple[list[float], list[float]] = ([], [])
    all_s: list[float] = []
    all_t: list[float] = []
    for m, out in zip(meta, fb_result.loss_fn_outputs, strict=True):
        trained = list(out["logprobs"].data)
        sel = [
            (float(lp), int(k))
            for lp, keep, k in zip(trained, m["mask"], m["turn_of"], strict=True)
            if keep
        ]
        if len(sel) != len(m["sampled"]):
            raise AssertionError(
                f"Sampled/trained logprob count mismatch: {len(sel)} vs {len(m['sampled'])}"
            )
        by_k: dict[int, list[int]] = {}
        for j, (_, k) in enumerate(sel):
            by_k.setdefault(k, []).append(j)
        max_k = max(by_k) if by_k else 0
        for k, idxs in by_k.items():
            s_list, t_list = per_turn.setdefault(k + 1, ([], []))
            s_list.extend(m["sampled"][j] for j in idxs)
            t_list.extend(sel[j][0] for j in idxs)
            if k > 0:
                after_b[0].extend(m["sampled"][j] for j in idxs[:boundary_window])
                after_b[1].extend(sel[j][0] for j in idxs[:boundary_window])
            if k < max_k:
                before_b[0].extend(m["sampled"][j] for j in idxs[-boundary_window:])
                before_b[1].extend(sel[j][0] for j in idxs[-boundary_window:])
        all_s.extend(m["sampled"])
        all_t.extend(lp for lp, _ in sel)
    diffs = [t - s for s, t in zip(all_s, all_t, strict=True)]
    return {
        "kl_sample_train_v2": kl_sample_train_v2(all_s, all_t) if all_s else None,
        "max_abs_logprob_diff": max((abs(d) for d in diffs), default=None),
        "mean_signed_logprob_diff": statistics.fmean(diffs) if diffs else None,
        "by_turn": {t: kl_sample_train_v2(*v) for t, v in sorted(per_turn.items())},
        "tokens_by_turn": {t: len(v[0]) for t, v in sorted(per_turn.items())},
        "first_tokens_after_boundary": kl_sample_train_v2(*after_b) if after_b[0] else None,
        "last_tokens_before_boundary": kl_sample_train_v2(*before_b) if before_b[0] else None,
    }


# ------------------------------------------------------------------ Stock Tinker client helpers
@contextmanager
def tinker_session(base_url: str, api_key: str) -> Generator[tinker.ServiceClient]:
    """Open a stock Tinker ServiceClient session and finish it cleanly on exit."""
    if not base_url:
        raise ValueError("Pass --base-url or set TINKER_BASE_URL")
    if not api_key:
        raise ValueError("Set TINKER_API_KEY in the environment")
    service = tinker.ServiceClient(base_url=base_url, api_key=api_key)
    error: BaseException | None = None
    try:
        yield service
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            session_id = service.holder.get_session_id()
            resp = httpx.post(
                f"{base_url.rstrip('/')}/api/v1/sessions/{session_id}/finish",
                headers={"X-API-Key": api_key},
                json={"reason": {"type": "client_done"}},
                timeout=30,
            )
            if resp.status_code not in (404, 410):
                resp.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            if error is None:
                raise
            error.add_note(f"Session finish failed ({type(exc).__name__})")
        finally:
            service.holder.close()


def create_sampler(
    service: tinker.ServiceClient,
    *,
    base_model: str | None = None,
    model_path: str | None = None,
    stability: StabilityRegime = "score_centering",
) -> _SamplerLike:
    """Create a Tinker sampling client, enabling score-centering capture when available."""
    sampler = service.create_sampling_client(
        base_model=base_model if model_path is None else None,
        model_path=model_path,
    )
    if stability != "score_centering":
        return sampler
    try:
        # Optional Spindle extension for server-side score-centering probability capture.
        from spindle.tinker import StabilitySamplingClient
    except ImportError:
        return sampler
    return StabilitySamplingClient(
        sampler,
        record_stability_info={
            "routed_experts": False,
            "sampling_mask": True,
            "sampling_probabilities": True,
        },
    )


def make_verifier_fn(
    verifier_cmd: str | None = None,
) -> Callable[[Mapping[str, Any], str], dict[str, Any]]:
    """Build a verifier callable using local `verify_candidate` or an external worker command."""
    if not verifier_cmd:
        return lambda task, code: verify_candidate(task, code, isolated=True)

    cmd = verifier_cmd.split()

    def _run_external(task: Mapping[str, Any], code: str) -> dict[str, Any]:
        job = build_verify_job(task, code)
        proc = subprocess.run(
            cmd,
            input=json.dumps(job),
            capture_output=True,
            text=True,
            timeout=900,
        )
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("KVERIFY_RESULT "):
                return json.loads(line[len("KVERIFY_RESULT ") :])
        return {
            "sandbox_error": f"external verifier exited {proc.returncode}: {proc.stderr[-500:]}"
        }

    return _run_external


# ------------------------------------------------------------------ Trainer
@dataclass
class TrainConfig:
    model: str
    base_url: str
    output_dir: str
    arm: ArmName = "arm2_multiturn_roofline"
    tokenizer: str = ""
    dataset_dir: str = ""
    gpu: str = "H100"
    feedback_mode: FeedbackMode = "roofline"
    stability: StabilityRegime = "score_centering"
    rank: int = 32
    n_updates: int = 12
    n_traj: int = 4
    n_turns: int = 4
    problems_per_update: int = 10
    dapo_enabled: bool = True
    dapo_target_groups: int = 10
    dapo_wave1_problems: int = 12
    dapo_extra_wave_size: int = 4
    dapo_max_extra_waves: int = 1
    dapo_min_adv_abs: float = 1e-4
    turn1_tokens: int = 4096
    refine_tokens: int = 4096
    feedback_tokens: int = 768
    episode_ceiling: int = 49152
    reasoning_effort: str | None = "low"
    temperature: float = 1.0
    top_p: float = 1.0
    learning_rate: float = 1e-4
    grad_clip_norm: float = 1.0
    loss_denominator: int = 163_840
    checkpoint_every: int = 4
    checkpoint_ttl: int = 7 * 86400
    max_parallel: int = 40
    verify_attempts: int = 3
    seed: int = 20261201
    init_state_path: str = ""
    verifier_cmd: str = ""
    schedule: list[list[str]] = field(default_factory=list)
    dapo_reserve: list[str] = field(default_factory=list)


class KernelRLTrainer:
    """Self-contained Tinker SDK trainer for Arms 1–4 with DAPO and episode concurrency caps."""

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        verify_fn: Callable[[Mapping[str, Any], str], dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = cfg
        if tokenizer is None:
            from transformers import AutoTokenizer

            tok_name = cfg.tokenizer or cfg.model
            loaded_tok = AutoTokenizer.from_pretrained(tok_name)
            if loaded_tok is None:
                raise RuntimeError(f"Could not load tokenizer from {tok_name!r}")
            self.tok: PreTrainedTokenizerBase = loaded_tok
        else:
            self.tok = tokenizer
        self.verify_fn = verify_fn or make_verifier_fn(cfg.verifier_cmd or None)
        self.stop_ids = [int(self.tok.eos_token_id)] if self.tok.eos_token_id is not None else []

        train_tasks = (
            load_split("train", cfg.dataset_dir) if cfg.dataset_dir else training_candidates()
        )
        self.tasks = {str(t["pid"]): t for t in train_tasks}
        if not cfg.schedule:
            per_step = cfg.dapo_wave1_problems if cfg.dapo_enabled else cfg.problems_per_update
            cfg.schedule, cfg.dapo_reserve = build_nonrepeating_schedule(
                train_tasks,
                n_updates=cfg.n_updates,
                problems_per_update=per_step,
                seed=cfg.seed,
            )
        self.out = Path(cfg.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        self._reserve_cursor = 0

    def _next_reserve_pids(self, count: int, used: set[str]) -> list[str]:
        picked: list[str] = []
        pool = self.cfg.dapo_reserve
        scanned = 0
        while len(picked) < count and scanned < len(pool):
            pid = pool[self._reserve_cursor % len(pool)]
            self._reserve_cursor += 1
            scanned += 1
            if pid not in used and pid in self.tasks:
                picked.append(pid)
                used.add(pid)
        return picked

    def _sample(
        self, sampler: _SamplerLike, prompt: Sequence[int], max_tokens: int
    ) -> tuple[types.SampledSequence, float]:
        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
        }
        if self.stop_ids:
            kwargs["stop"] = self.stop_ids
        if self.cfg.stability == "score_centering":
            kwargs["top_k"] = SCORE_CENTERING_TOP_K
        params = types.SamplingParams(**kwargs)
        last_err: BaseException | None = None
        for attempt in range(5):
            t0 = time.time()
            try:
                resp = sampler.sample(types.ModelInput.from_ints(list(prompt)), 1, params).result(
                    CALL_TIMEOUT_S
                )
                return resp.sequences[0], round(time.time() - t0, 2)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"Sampling failed after retries: {last_err}")

    def _verify_with_retry(
        self, task: Mapping[str, Any], code: str
    ) -> tuple[dict[str, Any], int, float]:
        t0 = time.time()
        res: dict[str, Any] = {}
        for attempt in range(1, self.cfg.verify_attempts + 1):
            res = self.verify_fn(task, code)
            if not (res.get("sandbox_error") or res.get("harness_error")):
                return res, attempt, round(time.time() - t0, 2)
            if attempt < self.cfg.verify_attempts:
                time.sleep(3 * attempt)
        return res, self.cfg.verify_attempts, round(time.time() - t0, 2)

    def _run_episode(
        self,
        sampler: _SamplerLike,
        pid: str,
        traj: int,
        step: int,
        model_path: str,
    ) -> dict[str, Any]:
        cfg = self.cfg
        task = self.tasks[pid]
        prompt = encode_chat(
            self.tok,
            [{"role": "user", "content": task_prompt(task, cfg.gpu)}],
            reasoning_effort=cfg.reasoning_effort,
        )
        turns: list[RolloutTurn] = []
        recs: list[dict[str, Any]] = []
        terminal = "max_turns"
        t_ep = time.time()

        for t in range(cfg.n_turns):
            max_new = cfg.turn1_tokens if t == 0 else cfg.refine_tokens
            if len(prompt) + max_new > cfg.episode_ceiling:
                terminal = "episode_token_ceiling"
                break
            seq, sample_s = self._sample(sampler, prompt, max_new)
            text = str(self.tok.decode(list(seq.tokens), skip_special_tokens=False))
            parsed = parse_response(text)
            truncated = "length" in str(seq.stop_reason).lower()
            code = (
                extract_code(parsed.content)
                if (parsed.thinking_complete and not truncated)
                else None
            )
            complete_code = code is not None and not truncated

            res: dict[str, Any] | None = None
            v_att, verify_s = 0, 0.0
            if complete_code and code is not None:
                res, v_att, verify_s = self._verify_with_retry(task, code)

            infra_failed = bool(
                (res or {}).get("sandbox_error") or (res or {}).get("harness_error")
            )
            valid = bool((res or {}).get("valid")) and not infra_failed
            beats_compile = bool((res or {}).get("beats_compile")) and valid
            reward = 0.0 if infra_failed else kernel_reward(res)

            turns.append(RolloutTurn(list(prompt), seq))
            recs.append(
                {
                    "turn": t + 1,
                    "prompt_len": len(prompt),
                    "completion_tokens": len(seq.tokens),
                    "stop_reason": str(seq.stop_reason),
                    "sample_s": sample_s,
                    "verify_s": verify_s,
                    "verify_attempts": v_att,
                    "complete_code": complete_code,
                    "truncated": truncated,
                    "valid": valid,
                    "beats_compile": beats_compile,
                    "reward": reward,
                    "speedup_vs_compile": (res or {}).get("reward_speedup_vs_compile"),
                    "infra_failed": infra_failed,
                    "code": code if beats_compile else None,
                }
            )
            if infra_failed:
                terminal = "verifier_infra_failure"
                break
            if t + 1 < cfg.n_turns:
                fb = format_turn_feedback(
                    res,
                    turn=t + 1,
                    n_turns=cfg.n_turns,
                    gpu=cfg.gpu,
                    feedback_mode=cfg.feedback_mode,
                    code_found=complete_code,
                    truncated=truncated,
                    completion_tokens=len(seq.tokens),
                )
                fb = cap_feedback(self.tok, fb, cfg.feedback_tokens)
                prompt = extend_prompt(
                    self.tok,
                    prompt,
                    list(seq.tokens),
                    [{"role": "user", "content": fb}],
                    reasoning_effort=cfg.reasoning_effort,
                )

        return {
            "pid": pid,
            "family": task.get("family"),
            "traj": traj,
            "step": step,
            "model_path": model_path,
            "turns": turns,
            "recs": recs,
            "terminal": terminal,
            "wall_s": round(time.time() - t_ep, 2),
        }

    def _rollout_wave(
        self,
        sampler: _SamplerLike,
        pids: Sequence[str],
        step: int,
        model_path: str,
    ) -> list[dict[str, Any]]:
        jobs = [(pid, k) for pid in pids for k in range(self.cfg.n_traj)]
        episodes: list[dict[str, Any]] = []
        workers = max(1, min(len(jobs), self.cfg.max_parallel))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(self._run_episode, sampler, pid, k, step, model_path) for pid, k in jobs
            ]
            for fut in futs:
                try:
                    episodes.append(fut.result())
                except Exception:  # noqa: BLE001
                    print("EPISODE_ERROR:\n" + traceback.format_exc()[-1500:], flush=True)
        return episodes

    def _rollout_with_dapo(
        self,
        sampler: _SamplerLike,
        initial_pids: Sequence[str],
        step: int,
        model_path: str,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        cfg = self.cfg
        used = set(initial_pids)
        episodes = self._rollout_wave(sampler, initial_pids, step, model_path)
        waves = 1

        def _count_active(eps: Sequence[dict[str, Any]]) -> tuple[int, int]:
            groups: dict[str, list[dict[str, Any]]] = {}
            for ep in eps:
                if ep["terminal"] != "verifier_infra_failure" and ep["turns"]:
                    groups.setdefault(str(ep["pid"]), []).append(ep)
            active = sum(
                1
                for members in groups.values()
                if group_has_signal(
                    cfg.arm,
                    [[r["reward"] for r in m["recs"]] for m in members],
                    cfg.n_turns,
                    min_adv_abs=cfg.dapo_min_adv_abs,
                )
            )
            return active, len(groups)

        active, raw_groups = _count_active(episodes)
        while (
            cfg.dapo_enabled
            and active < cfg.dapo_target_groups
            and waves <= cfg.dapo_max_extra_waves
        ):
            extra = self._next_reserve_pids(cfg.dapo_extra_wave_size, used)
            if not extra:
                break
            episodes.extend(self._rollout_wave(sampler, extra, step, model_path))
            waves += 1
            active, raw_groups = _count_active(episodes)

        return episodes, {
            "waves_used": waves,
            "raw_groups": raw_groups,
            "active_groups_found": active,
            "total_episodes": len(episodes),
        }

    def build_batch(self, episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Filter zero-variance groups (DAPO) and pack each kept episode into one Datum."""
        cfg = self.cfg
        groups: dict[str, list[dict[str, Any]]] = {}
        for ep in episodes:
            if ep["terminal"] != "verifier_infra_failure" and ep["turns"]:
                groups.setdefault(str(ep["pid"]), []).append(ep)

        datums: list[types.Datum] = []
        meta: list[dict[str, Any]] = []
        kept_groups = 0
        filtered_zero_var = 0
        for pid, members in groups.items():
            if len(members) < 2:
                continue
            rewards = [[float(r["reward"]) for r in m["recs"]] for m in members]
            has_sig = group_has_signal(
                cfg.arm, rewards, cfg.n_turns, min_adv_abs=cfg.dapo_min_adv_abs
            )
            if cfg.dapo_enabled and not has_sig:
                filtered_zero_var += 1
                continue
            if cfg.dapo_enabled and kept_groups >= cfg.dapo_target_groups:
                continue
            adv = arm_advantages(cfg.arm, rewards, cfg.n_turns)
            kept_groups += 1
            for member, turn_adv in zip(members, adv, strict=True):
                datum, sampled_lps, mask, turn_of = pack_rollout_datum(
                    member["turns"],
                    turn_adv,
                    stability=cfg.stability,
                    denominator=cfg.loss_denominator,
                )
                datums.append(datum)
                meta.append(
                    {
                        "pid": pid,
                        "traj": member["traj"],
                        "adv": turn_adv,
                        "sampled": sampled_lps,
                        "mask": mask,
                        "turn_of": turn_of,
                    }
                )
        return {
            "datums": datums,
            "meta": meta,
            "kept_groups": kept_groups,
            "filtered_zero_var_groups": filtered_zero_var,
            "kept_trajectories": len(datums),
            "n_sampled_targets": sum(sum(m["mask"]) for m in meta),
        }

    def run(self, *, api_key: str) -> dict[str, Any]:
        cfg = self.cfg
        prog_path = self.out / "progress.json"
        prog: dict[str, Any] = (
            json.loads(prog_path.read_text(encoding="utf-8"))
            if prog_path.is_file()
            else {"completed_updates": 0, "updates": [], "reserve_cursor": 0}
        )
        self._reserve_cursor = int(prog.get("reserve_cursor", 0))
        loss_fn = "score_centered" if cfg.stability == "score_centering" else "importance_sampling"
        loss_fn_config = (
            {"sampling_temperature": float(cfg.temperature)}
            if loss_fn == "score_centered"
            else None
        )

        with tinker_session(cfg.base_url, api_key) as service:
            saved = [u for u in prog["updates"] if u.get("state_path")]
            start = int(saved[-1]["update"]) if saved else 0
            if start > 0:
                last = saved[-1]
                trainer = service.create_training_client_from_state_with_optimizer(
                    last["state_path"]
                )
                sampler_path = str(last["sampler_path"])
            elif cfg.init_state_path:
                trainer = service.create_training_client_from_state(cfg.init_state_path)
                sampler_path = (
                    trainer.save_weights_for_sampler(
                        f"{cfg.arm}-s0", ttl_seconds=cfg.checkpoint_ttl
                    )
                    .result(CALL_TIMEOUT_S)
                    .path
                )
            else:
                trainer = service.create_lora_training_client(
                    base_model=cfg.model,
                    rank=cfg.rank,
                    seed=cfg.seed,
                    train_attn=True,
                    train_mlp=True,
                    train_unembed=False,
                )
                sampler_path = (
                    trainer.save_weights_for_sampler(
                        f"{cfg.arm}-s0", ttl_seconds=cfg.checkpoint_ttl
                    )
                    .result(CALL_TIMEOUT_S)
                    .path
                )

            sampler = create_sampler(service, model_path=sampler_path, stability=cfg.stability)
            for step in range(start, cfg.n_updates):
                t_step = time.time()
                episodes, dapo_info = self._rollout_with_dapo(
                    sampler, cfg.schedule[step], step, sampler_path
                )
                batch = self.build_batch(episodes)
                step_doc: dict[str, Any] = {
                    "step": step + 1,
                    "dapo": dapo_info,
                    "kept_groups": batch["kept_groups"],
                    "filtered_zero_var_groups": batch["filtered_zero_var_groups"],
                    "kept_trajectories": batch["kept_trajectories"],
                    "mean_reward": statistics.fmean(
                        [r["reward"] for e in episodes for r in e["recs"]] or [0.0]
                    ),
                    "best_of_traj_beats_compile": statistics.fmean(
                        [float(any(r["beats_compile"] for r in e["recs"])) for e in episodes]
                        or [0.0]
                    ),
                }
                if batch["datums"]:
                    if loss_fn_config is not None:
                        # Spindle accepts "score_centered" as a server-side loss extension.
                        fb = trainer.forward_backward(
                            batch["datums"],
                            cast(types.LossFnType, loss_fn),
                            loss_fn_config=loss_fn_config,
                        ).result(CALL_TIMEOUT_S)
                    else:
                        fb = trainer.forward_backward(
                            batch["datums"], "importance_sampling"
                        ).result(CALL_TIMEOUT_S)
                    step_doc["kl"] = compute_kl_diagnostics(batch["meta"], fb)
                    opt = trainer.optim_step(
                        types.AdamParams(
                            learning_rate=cfg.learning_rate,
                            grad_clip_norm=cfg.grad_clip_norm,
                        )
                    ).result(CALL_TIMEOUT_S)
                    step_doc["grad_norm"] = (opt.metrics or {}).get("grad_norm:mean")

                sampler_path = (
                    trainer.save_weights_for_sampler(
                        f"{cfg.arm}-s{step + 1}", ttl_seconds=cfg.checkpoint_ttl
                    )
                    .result(CALL_TIMEOUT_S)
                    .path
                )
                sampler = create_sampler(service, model_path=sampler_path, stability=cfg.stability)

                state_path: str | None = None
                if ((step + 1) % cfg.checkpoint_every == 0) or (step + 1 == cfg.n_updates):
                    state_path = (
                        trainer.save_state(
                            f"{cfg.arm}-state-s{step + 1}", ttl_seconds=cfg.checkpoint_ttl
                        )
                        .result(CALL_TIMEOUT_S)
                        .path
                    )

                step_doc["sampler_path"] = sampler_path
                step_doc["state_path"] = state_path
                step_doc["step_s"] = round(time.time() - t_step, 2)

                with (self.out / f"episodes_step{step + 1:03d}.jsonl").open(
                    "w", encoding="utf-8"
                ) as fh:
                    for ep in episodes:
                        fh.write(
                            json.dumps({k: v for k, v in ep.items() if k != "turns"}, default=str)
                            + "\n"
                        )
                (self.out / f"step{step + 1:03d}.json").write_text(
                    json.dumps(step_doc, indent=2, default=str), encoding="utf-8"
                )
                prog["completed_updates"] = step + 1
                prog["reserve_cursor"] = self._reserve_cursor
                prog["updates"].append(
                    {
                        "update": step + 1,
                        "sampler_path": sampler_path,
                        "state_path": state_path,
                        "step_s": step_doc["step_s"],
                    }
                )
                prog_path.write_text(json.dumps(prog, indent=2), encoding="utf-8")
                print(
                    f"step={step + 1}/{cfg.n_updates} mean_r={step_doc['mean_reward']:.3f} "
                    f"best_beats={step_doc['best_of_traj_beats_compile']:.3f} "
                    f"kept={batch['kept_groups']}/{dapo_info['raw_groups']} "
                    f"step_s={step_doc['step_s']}",
                    flush=True,
                )
        return prog


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Score-centered GRPO trainer for GPU Triton kernel RL."
    )
    parser.add_argument("--model", required=True, help="Model or Tinker deployment name.")
    parser.add_argument(
        "--tokenizer", default="", help="HF tokenizer path/ID (defaults to --model)."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("TINKER_BASE_URL", ""),
        help="Tinker / Spindle server URL (defaults to TINKER_BASE_URL).",
    )
    parser.add_argument(
        "--arm",
        choices=(
            "arm1_single_turn",
            "arm2_multiturn_roofline",
            "arm3_rft_multiturn_rl",
            "arm4_b200_native_rl",
        ),
        default="arm2_multiturn_roofline",
    )
    parser.add_argument("--gpu", default="H100", help="Target GPU label (H100 or B200).")
    parser.add_argument("--feedback-mode", choices=("roofline", "timing_only"), default="roofline")
    parser.add_argument(
        "--stability", choices=("score_centering", "none"), default="score_centering"
    )
    parser.add_argument(
        "--dataset-dir", default="", help="Optional directory containing train.jsonl."
    )
    parser.add_argument("--output-dir", default="runs/kernel_rl")
    parser.add_argument(
        "--init-state-path", default="", help="Optional Tinker state path for RFT warm-start."
    )
    parser.add_argument("--verifier-cmd", default="", help="Optional external verifier command.")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--n-updates", type=int, default=12)
    parser.add_argument("--n-traj", type=int, default=None)
    parser.add_argument("--n-turns", type=int, default=None)
    parser.add_argument("--problems-per-update", type=int, default=10)
    parser.add_argument("--dapo-target-groups", type=int, default=10)
    parser.add_argument("--dapo-wave1-problems", type=int, default=12)
    parser.add_argument("--dapo-extra-wave-size", type=int, default=4)
    parser.add_argument("--dapo-max-extra-waves", type=int, default=1)
    parser.add_argument("--no-dapo", action="store_true")
    parser.add_argument("--loss-denominator", type=int, default=163_840)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-parallel", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args(argv)

    is_single = args.arm == "arm1_single_turn"
    default_traj = 16 if is_single else 4
    default_turns = 1 if is_single else 4
    default_parallel = 20 if args.gpu.upper() == "B200" else 40
    return TrainConfig(
        model=args.model,
        tokenizer=args.tokenizer,
        base_url=args.base_url,
        output_dir=args.output_dir,
        arm=args.arm,
        gpu=args.gpu,
        feedback_mode=args.feedback_mode,
        stability=args.stability,
        dataset_dir=args.dataset_dir,
        init_state_path=args.init_state_path,
        verifier_cmd=args.verifier_cmd,
        rank=args.rank,
        n_updates=args.n_updates,
        n_traj=args.n_traj if args.n_traj is not None else default_traj,
        n_turns=args.n_turns if args.n_turns is not None else default_turns,
        problems_per_update=args.problems_per_update,
        dapo_enabled=not args.no_dapo,
        dapo_target_groups=args.dapo_target_groups,
        dapo_wave1_problems=args.dapo_wave1_problems,
        dapo_extra_wave_size=args.dapo_extra_wave_size,
        dapo_max_extra_waves=args.dapo_max_extra_waves,
        loss_denominator=args.loss_denominator,
        learning_rate=args.learning_rate,
        max_parallel=args.max_parallel if args.max_parallel is not None else default_parallel,
        seed=args.seed,
    )


def main() -> None:
    cfg = parse_args()
    api_key = os.environ.get("TINKER_API_KEY", "")
    KernelRLTrainer(cfg).run(api_key=api_key)


if __name__ == "__main__":
    main()
