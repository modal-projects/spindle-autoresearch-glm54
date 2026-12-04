"""Held-out evaluation, fact-level F4/F1 scoring, exact context-cap replay, and paired statistics."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import math
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import tinker

from retrieval import (
    DEFAULT_WORKERS,
    FILING_SYSTEM_PROMPT,
    FILING_TOOL_SCHEMAS,
    READONLY_V1_TOOLS,
    READONLY_V2_TOOLS,
    SEC_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    CorpusIndex,
    FactGroup,
    HarnessConfig,
    QueryExample,
    SearchSession,
    SearchToolExecutor,
    Split,
    create_retrieval_pool,
    format_budget_line,
    load_examples,
    resolve_eval_selection,
)

# GLM-5.4 special token IDs for native XML tool calling.
EOS_TOKEN_ID = 154820
SYSTEM_TOKEN_ID = 154826
USER_TOKEN_ID = 154827
ASSISTANT_TOKEN_ID = 154828
OBSERVATION_TOKEN_ID = 154829
THINK_START_ID = 154841
THINK_END_ID = 154842
TOOL_CALL_START_ID = 154843
TOOL_CALL_END_ID = 154844
STOP_TOKEN_IDS = [EOS_TOKEN_ID, USER_TOKEN_ID, OBSERVATION_TOKEN_ID]

BAD_ENDING_REWARD = -0.2
OVERFLOW_GUARD = 64
DEFAULT_REPLAY_CAPS = (32_768, 49_152, 65_536, 98_304, 131_072)

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_ARG_PAIR_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_TRAILING_STOP_RE = re.compile(r"(?:<\|observation\|>|<\|user\|>|<\|endoftext\|>)+\s*$")
_STRING_ARG_KEYS = frozenset({"query", "pattern", "document_id", "doc_id", "company_filter"})


# ---------------------------------------------------------------------------
# Fact-level F4/F1/precision/recall/trajectory-recall/curation-gap metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalScore:
    precision: float
    recall: float
    f_beta: float
    f1: float
    f4: float
    true_positives: int
    submitted: int
    relevant: int
    final_answer_recall: float = 0.0


@dataclass(frozen=True)
class RewardConfig:
    beta: float = 4.0
    penalize_empty_finish: bool = True
    format_penalty: float = 0.0


def f_beta_value(precision: float, recall: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    return (1.0 + b2) * precision * recall / denom if denom > 0.0 else 0.0


def score_submission(
    submitted_ids: Sequence[str],
    qrels: Mapping[str, int],
    *,
    beta: float = 4.0,
    fact_groups: Sequence[FactGroup] = (),
) -> RetrievalScore:
    """Score curated chunks using Harness-1's fact-level recall and chunk-level precision."""
    if beta <= 0.0:
        raise ValueError("beta must be strictly positive")
    submitted = list(dict.fromkeys(submitted_ids))
    relevant = {doc_id for doc_id, grade in qrels.items() if grade > 0}
    tp = len(set(submitted) & relevant)
    precision = tp / len(submitted) if submitted else 0.0

    if fact_groups:
        sub_set = set(submitted)
        covered = sum(bool(sub_set.intersection(g.chunk_ids)) for g in fact_groups)
        recall = covered / len(fact_groups)
        final_groups = [g for g in fact_groups if g.is_final_answer]
        final_recall = (
            sum(bool(sub_set.intersection(g.chunk_ids)) for g in final_groups) / len(final_groups)
            if final_groups
            else 0.0
        )
        rel_count = len(fact_groups)
    else:
        recall = tp / len(relevant) if relevant else 0.0
        final_recall = recall
        rel_count = len(relevant)

    return RetrievalScore(
        precision=precision,
        recall=recall,
        f_beta=f_beta_value(precision, recall, beta),
        f1=f_beta_value(precision, recall, 1.0),
        f4=f_beta_value(precision, recall, 4.0),
        true_positives=tp,
        submitted=len(submitted),
        relevant=rel_count,
        final_answer_recall=final_recall,
    )


def candidate_recall(
    encountered_ids: Sequence[str],
    qrels: Mapping[str, int],
    fact_groups: Sequence[FactGroup] = (),
) -> float:
    """Fraction of required facts surfaced anywhere in the trajectory."""
    if fact_groups:
        seen = set(encountered_ids)
        return sum(bool(seen.intersection(g.chunk_ids)) for g in fact_groups) / len(fact_groups)
    relevant = {doc_id for doc_id, grade in qrels.items() if grade > 0}
    return len(set(encountered_ids) & relevant) / len(relevant) if relevant else 0.0


def compute_episode_reward(
    *,
    curated_ids: Sequence[str],
    encountered_ids: Sequence[str],
    qrels: Mapping[str, int],
    fact_groups: Sequence[FactGroup],
    finished: bool,
    invalid_curations: int,
    format_errors: int,
    cfg: RewardConfig = RewardConfig(),
) -> tuple[float, dict[str, float]]:
    """Compute scalar F4 terminal reward (with empty-curation floor) and retrieval metrics."""
    score = score_submission(curated_ids, qrels, beta=cfg.beta, fact_groups=fact_groups)
    traj_recall = candidate_recall(encountered_ids, qrels, fact_groups)
    value = (
        BAD_ENDING_REWARD if (cfg.penalize_empty_finish and score.submitted == 0) else score.f_beta
    )
    if cfg.format_penalty > 0.0 and format_errors > 0:
        value = max(-1.0, value - cfg.format_penalty)

    metrics: dict[str, float] = {
        "reward": float(value),
        "precision": float(score.precision),
        "recall": float(score.recall),
        "f1": float(score.f1),
        "f4": float(score.f4),
        "final_answer_recall": float(score.final_answer_recall),
        "trajectory_recall": float(traj_recall),
        "curation_gap": float(max(0.0, traj_recall - score.recall)),
        "true_positives": float(score.true_positives),
        "curated_documents": float(score.submitted),
        "relevant_facts": float(score.relevant),
        "empty_curation": float(score.submitted == 0),
        "finished": float(finished),
        "format_errors": float(format_errors),
        "has_format_error": float(format_errors > 0),
        "invalid_curations": float(invalid_curations),
    }
    return float(value), metrics


# ---------------------------------------------------------------------------
# GLM-5.4 XML tool parser, prompt renderer, and prefix-preserving episode loop
# ---------------------------------------------------------------------------


def derive_sample_seed(
    base_seed: int, attempt_idx: int, group_idx: int, draw_idx: int, turn_idx: int
) -> int:
    payload = (
        f"{int(base_seed)}:{int(attempt_idx)}:{int(group_idx)}:{int(draw_idx)}:{int(turn_idx)}"
    )
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFF_FFFF


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    arguments: dict[str, Any]
    raw_block: str
    canonical: bool = True
    duplicate_arg_keys: int = 0


@dataclass(frozen=True)
class ParsedAssistantTurn:
    thinking: str
    visible_text: str
    tool_calls: list[ParsedToolCall]
    format_errors: int
    unclosed_think: bool
    unclosed_tool_call: bool
    duplicate_arg_keys: int = 0


class PromptRendererLike(Protocol):
    def build_initial_prompt_tokens(
        self, query_text: str, *, filing_tools: bool = False
    ) -> list[int]: ...
    def build_tool_response_delta_tokens(
        self, tool_responses: Sequence[str], *, prev_ended_with_observation: bool
    ) -> list[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


class SamplerLike(Protocol):
    def sample(
        self, *, prompt: tinker.ModelInput, num_samples: int, sampling_params: tinker.SamplingParams
    ) -> object: ...


class TokenizerLike(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = ...) -> list[int]: ...
    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = ...) -> str: ...
    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str: ...


def _coerce_arg_value(key: str, raw_val: str) -> object:
    stripped = raw_val.strip()
    if key in _STRING_ARG_KEYS:
        if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
            try:
                decoded = json.loads(stripped)
                if isinstance(decoded, str):
                    return decoded
            except json.JSONDecodeError:
                pass
        return raw_val
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return stripped


def parse_glm_assistant_output(raw_text: str) -> ParsedAssistantTurn:
    """Parse one GLM-5.4 assistant turn emitted after `<|assistant|><think>`."""
    cleaned = _TRAILING_STOP_RE.sub("", raw_text)
    unclosed_think = "</think>" not in cleaned
    if not unclosed_think:
        thinking, after_think = cleaned.split("</think>", 1)
    else:
        thinking, after_think = cleaned, ""
    thinking = thinking.removeprefix("<think>")

    scan = after_think if not unclosed_think else cleaned
    open_cnt, close_cnt = scan.count("<tool_call>"), scan.count("</tool_call>")
    unclosed_tc = open_cnt != close_cnt
    format_errors = int(unclosed_tc) + int(unclosed_think and open_cnt > 0)
    dup_total = 0
    tool_calls: list[ParsedToolCall] = []

    for match in _TOOL_CALL_RE.finditer(scan):
        block = match.group(1)
        first_arg = block.find("<arg_key>")
        if first_arg >= 0:
            name = block[:first_arg].strip()
            arg_region = block[first_arg:]
            pairs = _ARG_PAIR_RE.findall(arg_region)
            rebuilt = "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in pairs)
            args: dict[str, Any] = {}
            dup_cnt = 0
            for raw_k, raw_v in pairs:
                key = raw_k.strip()
                if key in args:
                    dup_cnt += 1
                args[key] = _coerce_arg_value(key, raw_v)
            dup_total += dup_cnt
            canonical = (
                bool(name)
                and dup_cnt == 0
                and (re.sub(r"\s+", "", arg_region) == re.sub(r"\s+", "", rebuilt))
            )
            if not canonical:
                format_errors += 1
            tool_calls.append(
                ParsedToolCall(
                    name=name,
                    arguments=args,
                    raw_block=block,
                    canonical=canonical,
                    duplicate_arg_keys=dup_cnt,
                )
            )
            continue

        stripped = block.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            format_errors += 1
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    raw_args = obj.get("arguments", {})
                    if isinstance(raw_args, str):
                        raw_args = json.loads(raw_args)
                    tool_calls.append(
                        ParsedToolCall(
                            name=obj["name"].strip(),
                            arguments=raw_args if isinstance(raw_args, dict) else {},
                            raw_block=block,
                            canonical=False,
                        )
                    )
            except json.JSONDecodeError:
                pass
        elif stripped and re.fullmatch(r"[A-Za-z0-9_.-]+", stripped):
            tool_calls.append(ParsedToolCall(name=stripped, arguments={}, raw_block=block))
        else:
            format_errors += 1

    visible = _TOOL_CALL_RE.sub("", after_think).strip()
    return ParsedAssistantTurn(
        thinking=thinking,
        visible_text=visible,
        tool_calls=tool_calls,
        format_errors=format_errors,
        unclosed_think=unclosed_think,
        unclosed_tool_call=unclosed_tc,
        duplicate_arg_keys=dup_total,
    )


class GlmPromptRenderer:
    """Token-in/token-out renderer preserving exact prompt prefixes across multi-turn rollouts."""

    def __init__(self, tokenizer: TokenizerLike, *, reasoning_effort: str = "low") -> None:
        self.tokenizer = tokenizer
        self.reasoning_effort = reasoning_effort
        self._obs_prefix_ids = [OBSERVATION_TOKEN_ID]
        self._gen_suffix_ids = list(
            self.tokenizer.encode("<|assistant|><think>", add_special_tokens=False)
        )
        if self._gen_suffix_ids != [ASSISTANT_TOKEN_ID, THINK_START_ID]:
            raise ValueError(f"Unexpected assistant generation suffix IDs: {self._gen_suffix_ids}")

    def build_initial_prompt_tokens(
        self, query_text: str, *, filing_tools: bool = False
    ) -> list[int]:
        sys_prompt = SEC_SYSTEM_PROMPT + (FILING_SYSTEM_PROMPT if filing_tools else "")
        schemas = TOOL_SCHEMAS + FILING_TOOL_SCHEMAS if filing_tools else TOOL_SCHEMAS
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": query_text},
        ]
        kwargs: dict[str, Any] = {
            "tools": schemas,
            "add_generation_prompt": True,
            "tokenize": False,
        }
        if self.reasoning_effort in ("low", "high", "max"):
            kwargs["reasoning_effort"] = self.reasoning_effort
        prompt_str = self.tokenizer.apply_chat_template(messages, **kwargs)
        return list(self.tokenizer.encode(prompt_str, add_special_tokens=False))

    def build_tool_response_delta_tokens(
        self, tool_responses: Sequence[str], *, prev_ended_with_observation: bool
    ) -> list[int]:
        body = "".join(f"<tool_response>{resp}</tool_response>" for resp in tool_responses)
        body_ids = list(self.tokenizer.encode(body, add_special_tokens=False))
        prefix = [] if prev_ended_with_observation else list(self._obs_prefix_ids)
        return prefix + body_ids + list(self._gen_suffix_ids)

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode(token_ids, skip_special_tokens=False))


@dataclass(frozen=True)
class SamplingSupport:
    """Sampler's normalized top-k support at each generated token (CSR layout)."""

    ids: list[int]
    offsets: list[int]
    logprobs: list[float]


@dataclass
class TurnRecord:
    turn_index: int
    prompt_offset: int
    delta_prompt_tokens: list[int]
    gen_tokens: list[int]
    gen_logprobs: list[float] | None
    stop_reason: str
    sequence_id: str | None
    latency_s: float
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_responses: list[str] = field(default_factory=list)
    format_errors: int = 0
    unclosed_think: bool = False
    unclosed_tool_call: bool = False
    sample_seed: int | None = None
    curated_after: list[str] = field(default_factory=list)
    encountered_new: list[str] = field(default_factory=list)
    sampling_support: SamplingSupport | None = None


@dataclass
class TrajectoryResult:
    query_id: str
    query: str
    tier: str
    num_facts: int
    reward: float
    metrics: dict[str, float]
    stop_reason: str
    turns: list[TurnRecord]
    curated_ids: list[str]
    encountered_ids: list[str]
    aggregate_prompt_tokens: int
    total_sampled_tokens: int
    final_context_tokens: int
    wall_time_s: float
    prefix_preserved: bool = True

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "tier": self.tier,
            "num_facts": self.num_facts,
            "reward": self.reward,
            "metrics": self.metrics,
            "stop_reason": self.stop_reason,
            "num_turns": len(self.turns),
            "curated_ids": self.curated_ids,
            "encountered_count": len(self.encountered_ids),
            "aggregate_prompt_tokens": self.aggregate_prompt_tokens,
            "total_sampled_tokens": self.total_sampled_tokens,
            "final_context_tokens": self.final_context_tokens,
            "wall_time_s": round(self.wall_time_s, 3),
            "prefix_preserved": self.prefix_preserved,
            "turns": [
                {
                    "turn": t.turn_index,
                    "prompt_tokens": t.prompt_offset + len(t.delta_prompt_tokens),
                    "gen_tokens": len(t.gen_tokens),
                    "stop_reason": t.stop_reason,
                    "sequence_id": t.sequence_id,
                    "sample_seed": t.sample_seed,
                    "tool_calls": t.tool_calls,
                    "format_errors": t.format_errors,
                    "curated_after": t.curated_after,
                    "encountered_new": t.encountered_new,
                }
                for t in self.turns
            ],
        }


def _extract_sampling_support(
    seq: object, *, num_tokens: int, require_sampling_support: bool
) -> tuple[SamplingSupport | None, Sequence[object] | None]:
    replay = getattr(seq, "replay", None)
    mask_ids_raw = getattr(replay, "sampling_mask_ids", None) if replay is not None else None
    if mask_ids_raw is None:
        if require_sampling_support:
            raise ValueError("Capture-enabled sampler returned no sampling support replay")
        return None, getattr(seq, "logprobs", None)

    mask_offsets_raw = getattr(replay, "sampling_mask_offsets", None)
    mask_lps_raw = getattr(replay, "sampling_mask_logprobs", None)
    samp_lps_raw = getattr(replay, "sampling_logprobs", None)
    mask_ids = [int(x) for x in mask_ids_raw]
    if (
        mask_offsets_raw is None
        or len(mask_offsets_raw) != num_tokens + 1
        or mask_lps_raw is None
        or len(mask_lps_raw) != len(mask_ids)
        or samp_lps_raw is None
        or len(samp_lps_raw) != num_tokens
    ):
        raise ValueError("Sampler returned incomplete or misaligned sampling support replay")
    mask_offsets = [int(x) for x in mask_offsets_raw]
    if mask_offsets[0] != 0 or mask_offsets[-1] != len(mask_ids):
        raise ValueError("Sampler returned invalid sampling_mask_offsets bounds")
    mask_lps: list[float] = []
    for lp in mask_lps_raw:
        if lp is None or isinstance(lp, bool) or not math.isfinite(float(lp)) or float(lp) > 0.0:
            raise ValueError(f"Sampler returned invalid sampling_mask_logprob: {lp!r}")
        mask_lps.append(float(lp))
    return SamplingSupport(ids=mask_ids, offsets=mask_offsets, logprobs=mask_lps), samp_lps_raw


async def _sample_one_turn(
    sampling_client: SamplerLike,
    prompt_tokens: Sequence[int],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 64,
    seed: int | None = None,
    timeout_s: float = 900.0,
    require_sampling_support: bool = False,
) -> tuple[list[int], list[float], str, str | None, SamplingSupport | None, float]:
    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stop": STOP_TOKEN_IDS,
    }
    if seed is not None:
        kwargs["seed"] = int(seed)
    params = tinker.SamplingParams(**kwargs)
    model_input = tinker.ModelInput.from_ints(list(prompt_tokens))
    t0 = time.perf_counter()
    fut: Any = sampling_client.sample(prompt=model_input, num_samples=1, sampling_params=params)
    if hasattr(fut, "result_async"):
        resp = await asyncio.wait_for(fut.result_async(), timeout=timeout_s)
    else:
        resp = await asyncio.to_thread(fut.result, timeout_s)
    latency = time.perf_counter() - t0
    if not getattr(resp, "sequences", None):
        raise ValueError("Sampler returned empty sequences list")
    seq = resp.sequences[0]
    tokens = [int(x) for x in seq.tokens]
    if not tokens:
        raise ValueError("Sampler returned an empty completion")
    support, raw_lps = _extract_sampling_support(
        seq, num_tokens=len(tokens), require_sampling_support=require_sampling_support
    )
    if raw_lps is None or len(raw_lps) != len(tokens):
        raise ValueError("Sampler returned missing or misaligned logprobs")
    logprobs: list[float] = []
    for lp in raw_lps:
        if lp is None or isinstance(lp, bool) or not math.isfinite(float(lp)):
            raise ValueError(f"Sampler returned nonfinite logprob: {lp!r}")
        logprobs.append(float(lp))
    seq_id = str(seq.sequence_id) if getattr(seq, "sequence_id", None) else None
    return tokens, logprobs, str(getattr(seq, "stop_reason", "unknown")), seq_id, support, latency


async def run_single_episode(
    *,
    example: QueryExample,
    index: CorpusIndex,
    renderer: PromptRendererLike,
    sampling_client: SamplerLike,
    harness: HarnessConfig,
    reward_cfg: RewardConfig = RewardConfig(),
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 64,
    turn_seed_fn: Callable[[int], int] | None = None,
    timeout_s: float = 900.0,
    require_sampling_support: bool = False,
    retrieval_pool: Executor | None = None,
) -> TrajectoryResult:
    """Run one prefix-preserving multi-turn search episode, stopping immediately on `finish`."""
    t_start = time.perf_counter()
    session = SearchSession()
    executor = SearchToolExecutor(index, harness, session, retrieval_pool=retrieval_pool)
    readonly_tools = READONLY_V2_TOOLS if harness.filing_tools else READONLY_V1_TOOLS

    prompt_tokens = renderer.build_initial_prompt_tokens(
        example.text, filing_tools=harness.filing_tools
    )
    if not prompt_tokens:
        raise ValueError("Renderer produced empty initial prompt")

    delta_tokens = list(prompt_tokens)
    prompt_offset = 0
    expected_prefix: list[int] | None = None
    turns: list[TurnRecord] = []
    tool_calls_used = 0
    agg_prompt_tokens = 0
    total_sampled = 0
    episode_stop = "max_turns"
    prefix_preserved = True

    for turn_idx in range(harness.max_turns):
        remaining_ctx = harness.max_trajectory_tokens - len(prompt_tokens)
        if remaining_ctx < OVERFLOW_GUARD:
            episode_stop = "context_overflow"
            break
        gen_budget = min(harness.max_generation_tokens, remaining_ctx)
        if expected_prefix is not None and (
            len(prompt_tokens) <= len(expected_prefix)
            or prompt_tokens[: len(expected_prefix)] != expected_prefix
        ):
            prefix_preserved = False

        turn_seed = turn_seed_fn(turn_idx) if turn_seed_fn is not None else None
        gen_tokens, gen_lps, stop_reason, seq_id, support, latency_s = await _sample_one_turn(
            sampling_client,
            prompt_tokens,
            max_tokens=gen_budget,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=turn_seed,
            timeout_s=timeout_s,
            require_sampling_support=require_sampling_support,
        )
        agg_prompt_tokens += len(prompt_tokens)
        total_sampled += len(gen_tokens)

        parsed = parse_glm_assistant_output(renderer.decode(gen_tokens))
        session.format_errors += parsed.format_errors
        session.duplicate_arg_keys += parsed.duplicate_arg_keys
        session.unclosed_think_turns += int(parsed.unclosed_think)
        session.unclosed_tool_call_turns += int(parsed.unclosed_tool_call)
        session.truncated_turns += int(stop_reason == "length")

        turn_rec = TurnRecord(
            turn_index=turn_idx,
            prompt_offset=prompt_offset,
            delta_prompt_tokens=delta_tokens,
            gen_tokens=gen_tokens,
            gen_logprobs=gen_lps,
            stop_reason=stop_reason,
            sequence_id=seq_id,
            latency_s=latency_s,
            tool_calls=[
                {"name": tc.name, "arguments": tc.arguments, "canonical": tc.canonical}
                for tc in parsed.tool_calls
            ],
            format_errors=parsed.format_errors,
            unclosed_think=parsed.unclosed_think,
            unclosed_tool_call=parsed.unclosed_tool_call,
            sample_seed=turn_seed,
            curated_after=list(session.curated_ids),
            sampling_support=support,
        )
        turns.append(turn_rec)

        if not parsed.tool_calls:
            if stop_reason == "length":
                episode_stop = "turn_truncated_no_tool"
            else:
                session.plain_text_turns += 1
                episode_stop = "plain_text_stop"
            break

        encountered_before = set(session.encountered_ids)
        responses: list[str] = []
        curated_counts: list[int] = []
        should_stop = False
        remaining_calls = max(0, harness.max_tool_calls - tool_calls_used)
        exec_prefix = parsed.tool_calls[:remaining_calls]
        overflow_tail = parsed.tool_calls[remaining_calls:]

        if len(exec_prefix) > 1 and all(tc.name in readonly_tools for tc in exec_prefix):
            tool_calls_used += len(exec_prefix)
            results = await asyncio.gather(
                *(executor.execute(tc.name, tc.arguments) for tc in exec_prefix)
            )
            for resp_str, stop_flag in results:
                responses.append(resp_str)
                curated_counts.append(len(session.curated_ids))
                if stop_flag:
                    should_stop = True
            for _ in overflow_tail:
                responses.append(json.dumps({"error": "maximum_tool_calls_reached"}))
                curated_counts.append(len(session.curated_ids))
                should_stop = True
        else:
            for tc in parsed.tool_calls:
                if tool_calls_used >= harness.max_tool_calls:
                    responses.append(json.dumps({"error": "maximum_tool_calls_reached"}))
                    curated_counts.append(len(session.curated_ids))
                    should_stop = True
                    continue
                tool_calls_used += 1
                resp_str, stop_flag = await executor.execute(tc.name, tc.arguments)
                responses.append(resp_str)
                curated_counts.append(len(session.curated_ids))
                if stop_flag:
                    # Stop immediately once `finish` executes so trailing curations cannot run.
                    should_stop = True
                    break

        context_used = len(prompt_tokens) + len(gen_tokens)
        if harness.filing_tools:
            responses = [
                f"{format_budget_line(turn_index=turn_idx, max_turns=harness.max_turns, context_used=context_used, max_context=harness.max_trajectory_tokens, curated_count=cnt)}\n{resp}"
                for resp, cnt in zip(responses, curated_counts, strict=True)
            ]

        turn_rec.tool_responses = responses
        turn_rec.curated_after = list(session.curated_ids)
        turn_rec.encountered_new = sorted(session.encountered_ids - encountered_before)

        if should_stop:
            episode_stop = "finish" if session.finished else "max_tool_calls"
            break

        expected_prefix = prompt_tokens + gen_tokens
        next_delta = renderer.build_tool_response_delta_tokens(
            responses,
            prev_ended_with_observation=bool(gen_tokens) and gen_tokens[-1] == OBSERVATION_TOKEN_ID,
        )
        if not next_delta:
            raise ValueError(f"Turn {turn_idx} produced empty observation delta tokens")
        prompt_offset = len(expected_prefix)
        delta_tokens = next_delta
        prompt_tokens = expected_prefix + next_delta

    reward_val, reward_metrics = compute_episode_reward(
        curated_ids=session.curated_ids,
        encountered_ids=sorted(session.encountered_ids),
        qrels=example.qrels,
        fact_groups=example.fact_groups,
        finished=session.finished,
        invalid_curations=session.invalid_curations,
        format_errors=session.format_errors,
        cfg=reward_cfg,
    )
    final_ctx = (
        turns[-1].prompt_offset + len(turns[-1].delta_prompt_tokens) + len(turns[-1].gen_tokens)
        if turns
        else len(prompt_tokens)
    )
    sampled_lps = [lp for t in turns for lp in (t.gen_logprobs or ())]
    surprisal = -sum(sampled_lps) / len(sampled_lps) if sampled_lps else 0.0

    full_metrics: dict[str, float] = {
        **reward_metrics,
        "turns": float(len(turns)),
        "bm25_calls": float(session.bm25_calls),
        "grep_calls": float(session.grep_calls),
        "read_calls": float(session.read_calls),
        "filing_search_calls": float(session.filing_search_calls),
        "filing_neighbors_calls": float(session.filing_neighbors_calls),
        "curate_calls": float(session.curate_calls),
        "drop_calls": float(session.drop_calls),
        "total_tool_calls": float(tool_calls_used),
        "tool_call_errors": float(session.tool_call_errors),
        "unknown_tool_calls": float(session.unknown_tool_calls),
        "aggregate_prompt_tokens": float(agg_prompt_tokens),
        "total_sampled_tokens": float(total_sampled),
        "final_context_tokens": float(final_ctx),
        "sample_surprisal": float(surprisal),
        "prefix_preserved": float(prefix_preserved),
        "hit_context_overflow": float(episode_stop == "context_overflow"),
        "hit_max_turns": float(episode_stop == "max_turns"),
    }

    return TrajectoryResult(
        query_id=example.query_id,
        query=example.text,
        tier=example.tier,
        num_facts=len(example.fact_groups),
        reward=reward_val,
        metrics=full_metrics,
        stop_reason=episode_stop,
        turns=turns,
        curated_ids=list(session.curated_ids),
        encountered_ids=sorted(session.encountered_ids),
        aggregate_prompt_tokens=agg_prompt_tokens,
        total_sampled_tokens=total_sampled,
        final_context_tokens=final_ctx,
        wall_time_s=time.perf_counter() - t_start,
        prefix_preserved=prefix_preserved,
    )


# ---------------------------------------------------------------------------
# Exact counterfactual replay under lower context caps
# ---------------------------------------------------------------------------


def capped_outcome(episode: Mapping[str, Any], cap: int) -> tuple[int, str]:
    """Return (turns surviving unchanged under context cap, truncation reason or '')."""
    for idx, turn in enumerate(episode["turns"]):
        prompt = int(turn["prompt_tokens"])
        if cap - prompt < OVERFLOW_GUARD:
            return idx, "context_overflow"
        if prompt + int(turn["gen_tokens"]) > cap:
            return idx, "turn_truncated_by_cap"
    return len(episode["turns"]), ""


def score_at_turn_limit(
    episode: Mapping[str, Any],
    n_turns: int,
    qrels: Mapping[str, int],
    fact_groups: Sequence[FactGroup],
) -> dict[str, float]:
    """Score the curated and encountered sets recorded after the last surviving turn."""
    if n_turns == len(episode["turns"]):
        m = episode["metrics"]
        return {k: float(m[k]) for k in ("f4", "f1", "precision", "recall", "trajectory_recall")}
    curated = episode["turns"][n_turns - 1]["curated_after"] if n_turns else []
    encountered = [cid for t in episode["turns"][:n_turns] for cid in t["encountered_new"]]
    score = score_submission(curated, qrels, beta=4.0, fact_groups=fact_groups)
    return {
        "f4": score.f4,
        "f1": score.f1,
        "precision": score.precision,
        "recall": score.recall,
        "trajectory_recall": candidate_recall(encountered, qrels, fact_groups),
    }


def analyze_context_caps(
    results_path: Path,
    data_dir: Path,
    split: Split,
    *,
    caps: Sequence[int] = DEFAULT_REPLAY_CAPS,
    seed: int = 0,
) -> dict[str, Any]:
    """Replay uncapped trajectories under lower context caps to measure paired truncation loss."""
    examples = {ex.query_id: ex for ex in load_examples(data_dir, split)}
    rows = [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    top_cap = max(caps)
    per_episode: list[dict[str, Any]] = []
    for row in rows:
        qid = str(row["query_id"])
        ex = examples[qid]
        for ep in row["tries"]:
            if "turns" not in ep or (ep["turns"] and "curated_after" not in ep["turns"][0]):
                raise ValueError(f"Episode for {qid} lacks per-turn curated_after snapshots")
            rec: dict[str, Any] = {
                "query_id": qid,
                "num_facts": int(row["num_facts"]),
                "final_context_tokens": int(ep["final_context_tokens"]),
                "stop_reason": str(ep["stop_reason"]),
            }
            for cap in caps:
                n_ok, reason = capped_outcome(ep, cap)
                rec[cap] = {
                    **score_at_turn_limit(ep, n_ok, ex.qrels, ex.fact_groups),
                    "truncated": bool(reason),
                }
            per_episode.append(rec)

    strata_out: dict[str, Any] = {}
    for label, keep in (
        ("all", lambda r: True),
        ("3", lambda r: r["num_facts"] == 3),
        ("5", lambda r: r["num_facts"] == 5),
        ("7", lambda r: r["num_facts"] == 7),
    ):
        eps = [r for r in per_episode if keep(r)]
        if not eps:
            continue
        by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in eps:
            by_query[rec["query_id"]].append(rec)
        cap_stats: dict[str, Any] = {}
        for cap in caps:
            base_q = [float(np.mean([r[cap]["f4"] for r in rs])) for rs in by_query.values()]
            top_q = [float(np.mean([r[top_cap]["f4"] for r in rs])) for rs in by_query.values()]
            mean_loss, lo, hi = paired_bootstrap_ci(base_q, top_q, seed=seed)
            cap_stats[str(cap)] = {
                "truncated_rate": float(np.mean([r[cap]["truncated"] for r in eps])),
                "f4": float(np.mean([r[cap]["f4"] for r in eps])),
                "recall": float(np.mean([r[cap]["recall"] for r in eps])),
                "trajectory_recall": float(np.mean([r[cap]["trajectory_recall"] for r in eps])),
                "f4_loss_vs_top": mean_loss,
                "f4_loss_ci95": [lo, hi],
            }
        uncapped = [r[top_cap] for r in eps]
        strata_out[label] = {
            "episodes": len(eps),
            "queries": len(by_query),
            "caps": cap_stats,
            "uncapped_decomposition": {
                "f4": float(np.mean([x["f4"] for x in uncapped])),
                "never_encountered_fact_share": float(
                    np.mean([1.0 - x["trajectory_recall"] for x in uncapped])
                ),
                "encountered_not_curated_share": float(
                    np.mean([x["trajectory_recall"] - x["recall"] for x in uncapped])
                ),
                "curated_recall": float(np.mean([x["recall"] for x in uncapped])),
                "precision": float(np.mean([x["precision"] for x in uncapped])),
            },
        }
    return {"episodes": len(per_episode), "queries": len(rows), "strata": strata_out}


# ---------------------------------------------------------------------------
# Paired bootstrap CIs, sign-flip permutation, exact McNemar, Holm-Bonferroni
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    before: Sequence[float],
    after: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (mean_diff, ci95_lo, ci95_hi) for `after - before` by query-level bootstrap."""
    if len(before) != len(after) or not before:
        raise ValueError("before and after must have equal non-zero length")
    diffs = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def paired_signflip_p(
    before: Sequence[float],
    after: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided paired sign-flip permutation p-value (exact when <= 16 nonzero pairs)."""
    if len(before) != len(after) or not before:
        raise ValueError("before and after must have equal non-zero length")
    diffs = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    nonzero = diffs[diffs != 0.0]
    if nonzero.size == 0:
        return 1.0
    threshold = abs(float(nonzero.sum())) - 1e-12
    if nonzero.size <= 16:
        hits = sum(
            abs(sum(x * s for x, s in zip(nonzero, signs, strict=True))) >= threshold
            for signs in itertools.product((-1.0, 1.0), repeat=int(nonzero.size))
        )
        return float(hits / (2 ** int(nonzero.size)))
    rng = np.random.default_rng(seed)
    flips = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, nonzero.size))
    null = np.abs(flips @ nonzero)
    return float((1 + int(np.sum(null >= threshold))) / (n_resamples + 1))


def exact_mcnemar_p(
    before_pass: Sequence[bool], after_pass: Sequence[bool]
) -> tuple[int, int, float]:
    """Exact two-sided binomial McNemar test returning (gained, lost, p_value)."""
    if len(before_pass) != len(after_pass):
        raise ValueError("before_pass and after_pass must have equal length")
    gained = sum(1 for a, b in zip(before_pass, after_pass, strict=True) if (not a) and b)
    lost = sum(1 for a, b in zip(before_pass, after_pass, strict=True) if a and (not b))
    total = gained + lost
    if total == 0:
        return 0, 0, 1.0
    k_min = min(gained, lost)
    tail = sum(math.comb(total, i) for i in range(k_min + 1)) / (2**total)
    return gained, lost, float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a family of named contrasts."""
    order = sorted(p_values, key=lambda k: p_values[k])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * float(p_values[key])))
        adjusted[key] = running
    return adjusted


def load_per_query_metrics(results_path: Path) -> dict[str, dict[str, Any]]:
    """Aggregate per-draw metrics to one query-level record per query_id."""
    out: dict[str, dict[str, Any]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tries = row["tries"]
        if not tries:
            continue
        out[str(row["query_id"])] = {
            "num_facts": int(row["num_facts"]),
            "f4": float(np.mean([t["metrics"]["f4"] for t in tries])),
            "f1": float(np.mean([t["metrics"]["f1"] for t in tries])),
            "precision": float(np.mean([t["metrics"]["precision"] for t in tries])),
            "recall": float(np.mean([t["metrics"]["recall"] for t in tries])),
            "trajectory_recall": float(np.mean([t["metrics"]["trajectory_recall"] for t in tries])),
            "curation_gap": float(np.mean([t["metrics"]["curation_gap"] for t in tries])),
            "empty_curation": float(np.mean([t["metrics"]["empty_curation"] for t in tries])),
            "best_f4": float(max(t["metrics"]["f4"] for t in tries)),
            "pass_all": bool(any(t["metrics"]["recall"] >= 1.0 - 1e-9 for t in tries)),
        }
    return out


def compare_runs(
    base_path: Path,
    candidate_path: Path,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two evaluation results.jsonl files on shared queries with paired tests."""
    base = load_per_query_metrics(base_path)
    cand = load_per_query_metrics(candidate_path)
    keys = sorted(set(base) & set(cand))
    if not keys:
        raise ValueError("No overlapping query IDs between base and candidate runs")
    if set(base) != set(cand):
        raise ValueError(f"Mismatched query sets: base={len(base)}, candidate={len(cand)}")

    metrics_out: dict[str, Any] = {}
    for metric in ("f4", "f1", "precision", "recall", "curation_gap", "empty_curation", "best_f4"):
        a = [float(base[k][metric]) for k in keys]
        b = [float(cand[k][metric]) for k in keys]
        diff, lo, hi = paired_bootstrap_ci(a, b, n_resamples=n_resamples, seed=seed)
        metrics_out[metric] = {
            "base": float(np.mean(a)),
            "candidate": float(np.mean(b)),
            "delta": diff,
            "ci95": [lo, hi],
            "p_signflip": paired_signflip_p(a, b, n_resamples=n_resamples, seed=seed),
        }
    gained, lost, p_mc = exact_mcnemar_p(
        [bool(base[k]["pass_all"]) for k in keys],
        [bool(cand[k]["pass_all"]) for k in keys],
    )
    metrics_out["pass_all"] = {
        "base": float(np.mean([base[k]["pass_all"] for k in keys])),
        "candidate": float(np.mean([cand[k]["pass_all"] for k in keys])),
        "gained": gained,
        "lost": lost,
        "p_mcnemar": p_mc,
    }
    return {"n_queries": len(keys), "metrics": metrics_out}


# ---------------------------------------------------------------------------
# Held-out evaluation runner and lexical BM25 reference CLI
# ---------------------------------------------------------------------------


def _make_service_client(base_url: str | None) -> tinker.ServiceClient:
    url = base_url or os.environ.get("TINKER_BASE_URL")
    return tinker.ServiceClient(base_url=url) if url else tinker.ServiceClient()


async def run_evaluation(
    *,
    data_dir: Path,
    split: str,
    tier_filter: str,
    model: str,
    tokenizer_id: str,
    checkpoint: str | None,
    base_url: str | None,
    output_dir: Path,
    harness_version: str,
    draws: int,
    max_parallel: int,
    max_trajectory_tokens: int,
    max_turns: int,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    # transformers is imported lazily so lightweight CPU tests do not require HF model caches.
    from transformers import AutoTokenizer

    meta_path = data_dir / "dataset.json"
    dataset_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    resolved_split, selected_ids = resolve_eval_selection(
        dataset_meta, split=split, tier_filter=tier_filter
    )
    examples = load_examples(data_dir, resolved_split, query_ids=selected_ids)
    index = CorpusIndex(data_dir)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    renderer = GlmPromptRenderer(tokenizer, reasoning_effort="low")
    harness = HarnessConfig(
        max_turns=max_turns,
        max_trajectory_tokens=max_trajectory_tokens,
        filing_tools=(harness_version == "v2"),
    )

    service = _make_service_client(base_url)
    sampler = (
        service.create_sampling_client(model_path=checkpoint)
        if checkpoint
        else service.create_sampling_client(base_model=model)
    )
    await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max_parallel)

    pool = create_retrieval_pool(data_dir, workers=workers)
    try:

        async def eval_one(pos: int, ex: QueryExample) -> dict[str, Any]:
            async def one_draw(draw_idx: int) -> dict[str, Any]:
                async with sem:
                    traj = await run_single_episode(
                        example=ex,
                        index=index,
                        renderer=renderer,
                        sampling_client=sampler,
                        harness=harness,
                        turn_seed_fn=lambda t: derive_sample_seed(seed, 0, pos, draw_idx, t),
                        retrieval_pool=pool,
                    )
                return traj.to_summary_dict()

            tries = await asyncio.gather(*(one_draw(d) for d in range(draws)))
            return {"query_id": ex.query_id, "num_facts": len(ex.fact_groups), "tries": list(tries)}

        rows = await asyncio.gather(*(eval_one(i, ex) for i, ex in enumerate(examples)))
    finally:
        pool.shutdown()

    results_path = output_dir / "results.jsonl"
    results_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    per_q = load_per_query_metrics(results_path)
    summary = {
        "split": resolved_split,
        "tier": tier_filter,
        "harness": harness_version,
        "queries": len(per_q),
        "draws": draws,
        "f4": float(np.mean([v["f4"] for v in per_q.values()])),
        "f1": float(np.mean([v["f1"] for v in per_q.values()])),
        "precision": float(np.mean([v["precision"] for v in per_q.values()])),
        "recall": float(np.mean([v["recall"] for v in per_q.values()])),
        "best_f4": float(np.mean([v["best_f4"] for v in per_q.values()])),
        "pass_all": float(np.mean([v["pass_all"] for v in per_q.values()])),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_lexical_baseline(
    data_dir: Path, *, split: str, tier_filter: str, ks: Sequence[int] = (5, 10, 25)
) -> dict[str, dict[str, float]]:
    """Score question-only BM25 top-k retrieval without any language model calls."""
    meta_path = data_dir / "dataset.json"
    dataset_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    resolved_split, selected_ids = resolve_eval_selection(
        dataset_meta, split=split, tier_filter=tier_filter
    )
    examples = load_examples(data_dir, resolved_split, query_ids=selected_ids)
    index = CorpusIndex(data_dir)
    max_k = max(ks)
    acc: dict[int, list[RetrievalScore]] = {k: [] for k in ks}
    for ex in examples:
        hits = index.bm25_search(ex.text, k=max_k, snippet_chars=0)
        doc_ids = [h.doc_id for h in hits]
        for k in ks:
            acc[k].append(score_submission(doc_ids[:k], ex.qrels, fact_groups=ex.fact_groups))
    return {
        str(k): {
            "f4": float(np.mean([s.f4 for s in scores])),
            "f1": float(np.mean([s.f1 for s in scores])),
            "precision": float(np.mean([s.precision for s in scores])),
            "recall": float(np.mean([s.recall for s in scores])),
        }
        for k, scores in acc.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SEC search checkpoints and compare runs."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run held-out evaluation on dev64 or test64.")
    p_run.add_argument("--data-dir", type=Path, required=True)
    p_run.add_argument("--split", choices=["dev", "test"], default="dev")
    p_run.add_argument("--tier", default="dev_std64")
    p_run.add_argument("--model", required=True)
    p_run.add_argument(
        "--tokenizer",
        default=None,
        help="Hugging Face tokenizer ID or path (defaults to --model; pass when --model is a server alias).",
    )
    p_run.add_argument("--checkpoint", default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--harness", choices=["v1", "v2"], default="v1")
    p_run.add_argument("--draws", type=int, default=4)
    p_run.add_argument("--max-parallel", type=int, default=24)
    p_run.add_argument("--max-trajectory-tokens", type=int, default=49_152)
    p_run.add_argument("--max-turns", type=int, default=40)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    p_lex = sub.add_parser("lexical", help="Evaluate question-only BM25 top-5/10/25 reference.")
    p_lex.add_argument("--data-dir", type=Path, required=True)
    p_lex.add_argument("--split", choices=["dev", "test"], default="dev")
    p_lex.add_argument("--tier", default="dev_std64")

    p_rep = sub.add_parser("replay", help="Replay uncapped trajectories under lower context caps.")
    p_rep.add_argument("--results", type=Path, required=True)
    p_rep.add_argument("--data-dir", type=Path, required=True)
    p_rep.add_argument("--split", choices=["train", "dev", "test"], default="dev")

    p_cmp = sub.add_parser("compare", help="Compare two evaluation results.jsonl files.")
    p_cmp.add_argument("base", type=Path)
    p_cmp.add_argument("candidate", type=Path)
    p_cmp.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.cmd == "run":
        summary = asyncio.run(
            run_evaluation(
                data_dir=args.data_dir,
                split=args.split,
                tier_filter=args.tier,
                model=args.model,
                tokenizer_id=args.tokenizer or args.model,
                checkpoint=args.checkpoint,
                base_url=args.base_url,
                output_dir=args.output_dir,
                harness_version=args.harness,
                draws=args.draws,
                max_parallel=args.max_parallel,
                max_trajectory_tokens=args.max_trajectory_tokens,
                max_turns=args.max_turns,
                seed=args.seed,
                workers=args.workers,
            )
        )
        print(json.dumps(summary, indent=2))
    elif args.cmd == "lexical":
        print(
            json.dumps(
                run_lexical_baseline(args.data_dir, split=args.split, tier_filter=args.tier),
                indent=2,
            )
        )
    elif args.cmd == "replay":
        print(json.dumps(analyze_context_caps(args.results, args.data_dir, args.split), indent=2))
    else:
        print(json.dumps(compare_runs(args.base, args.candidate, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
