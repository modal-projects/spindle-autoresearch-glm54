"""Fast offline unit tests for retrieval, Harness V1/V2, RL packing, replay, and statistics."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import train as train_mod
from eval import (
    ASSISTANT_TOKEN_ID,
    BAD_ENDING_REWARD,
    OBSERVATION_TOKEN_ID,
    THINK_START_ID,
    RewardConfig,
    SamplingSupport,
    TrajectoryResult,
    TurnRecord,
    analyze_context_caps,
    capped_outcome,
    compute_episode_reward,
    derive_sample_seed,
    exact_mcnemar_p,
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_signflip_p,
    parse_glm_assistant_output,
    run_single_episode,
    score_submission,
)
from retrieval import (
    CorpusIndex,
    Document,
    FactGroup,
    HarnessConfig,
    HealingProcessPool,
    QueryExample,
    SearchSession,
    SearchToolExecutor,
    audit_splits,
    build_sqlite_index,
    materialize_dataset_dir,
    prepare_sec_dataset,
    resolve_eval_selection,
    select_queries_disjoint,
    write_query_outputs,
)
from train import (
    ReplaySamplingClient,
    _make_rollout_sampler,
    compute_dr_grpo_groups,
    compute_sampler_trainer_kl,
    pack_trajectory,
    plan_forward_backward_chunks,
)

# ---------------------------------------------------------------------------
# 1. SQLite FTS5 BM25, bounded regex grep, Harness V2 filing tools, and healing pool
# ---------------------------------------------------------------------------


def _crash_worker() -> None:
    os._exit(1)


def _healthy_worker() -> int:
    return 42


def test_fts5_retrieval_grep_and_harness_v2_filing_tools(tmp_path: Path) -> None:
    docs = [
        Document(
            "0001104659-25-116966_35",
            "Northwest Biotherapeutics · 10-K · 2025",
            "Overview of dendritic cell therapy.",
        ),
        Document(
            "0001104659-25-116966_36",
            "Northwest Biotherapeutics · 10-K · 2025",
            "Eighth Amendment executed November 8, 2024 with milestone payments.",
        ),
        Document(
            "0001104659-25-116966_37",
            "Northwest Biotherapeutics · 10-K · 2025",
            "DCVax-Direct program in United Kingdom for inoperable tumors.",
        ),
        Document(
            "0001213900-25-031596_19",
            "Stran & Company · 10-K · 2025",
            "As of May 31, 2025 we had 153 full-time employees and 55 outside sales reps.",
        ),
    ]
    build_sqlite_index(tmp_path / "lexical.sqlite3", docs)
    index = CorpusIndex(tmp_path)

    bm25_hits = index.bm25_search("Eighth Amendment milestone payments", k=5, snippet_chars=120)
    assert bm25_hits[0].doc_id == "0001104659-25-116966_36"

    grep_hits = index.grep(r"153\s+full-time\s+employees", k=5, snippet_chars=120)
    assert [h.doc_id for h in grep_hits] == ["0001213900-25-031596_19"]

    # Harness V2 company-filtered BM25 isolates matching company filings only.
    filing_hits = index.bm25_filing_search("Stran", "employees sales", k=5, snippet_chars=120)
    assert [h.doc_id for h in filing_hits] == ["0001213900-25-031596_19"]
    assert (
        index.bm25_filing_search("Northwest", "153 full-time employees", k=5, snippet_chars=120)
        == []
    )

    # Harness V2 read_filing_neighbors fetches adjacent chunks in the same filing and unlocks curation.
    session = SearchSession()
    executor = SearchToolExecutor(index, HarnessConfig(filing_tools=True), session)
    _, stop_s = asyncio.run(
        executor.execute(
            "bm25_filing_search",
            {"company_filter": "Northwest", "query": "Eighth Amendment", "k": 1},
        )
    )
    assert not stop_s
    assert "0001104659-25-116966_36" in session.encountered_ids
    resp_n, stop_n = asyncio.run(
        executor.execute(
            "read_filing_neighbors", {"doc_id": "0001104659-25-116966_36", "window": 1}
        )
    )
    assert not stop_n
    neighbor_ids = [n["document_id"] for n in json.loads(resp_n)["neighbors"]]
    assert neighbor_ids == ["0001104659-25-116966_35", "0001104659-25-116966_37"]
    assert session.filing_search_calls == 1
    assert session.filing_neighbors_calls == 1
    assert "0001104659-25-116966_37" in session.encountered_ids

    # Harness V1 rejects V2-only tools cleanly as unknown_tool.
    v1_session = SearchSession()
    v1_exec = SearchToolExecutor(index, HarnessConfig(filing_tools=False), v1_session)
    v1_resp, _ = asyncio.run(
        v1_exec.execute("read_filing_neighbors", {"doc_id": "0001104659-25-116966_36"})
    )
    assert json.loads(v1_resp)["error"] == "unknown_tool"


def test_healing_process_pool_replaces_crashed_worker() -> None:
    pool = HealingProcessPool(lambda: ProcessPoolExecutor(max_workers=1))
    try:
        with pytest.raises(BrokenProcessPool):
            pool.submit(_crash_worker).result()
        assert pool.submit(_healthy_worker).result() == 42
        assert pool.replacements == 1
    finally:
        pool.shutdown()


# ---------------------------------------------------------------------------
# 2. Immediate stop on finish, tool call cap ordering, V2 budget line, and XML parser
# ---------------------------------------------------------------------------


class _FakeRenderer:
    def __init__(self, turns_text: list[str]) -> None:
        self._turns = list(turns_text)
        self._idx = 0

    def build_initial_prompt_tokens(
        self, query_text: str, *, filing_tools: bool = False
    ) -> list[int]:
        return [10, 11, 12, ASSISTANT_TOKEN_ID, THINK_START_ID]

    def build_tool_response_delta_tokens(
        self, tool_responses: list[str], *, prev_ended_with_observation: bool
    ) -> list[int]:
        prefix = [] if prev_ended_with_observation else [OBSERVATION_TOKEN_ID]
        return [*prefix, 50, 51, ASSISTANT_TOKEN_ID, THINK_START_ID]

    def decode(self, token_ids: list[int]) -> str:
        out = self._turns[self._idx]
        self._idx += 1
        return out


def _make_support(tokens: list[int]) -> SamplingSupport:
    ids = [tok for t in tokens for tok in (t, t + 1)]
    offsets = list(range(0, 2 * len(tokens) + 1, 2))
    lps = [math.log(0.75), math.log(0.25)] * len(tokens)
    return SamplingSupport(ids=ids, offsets=offsets, logprobs=lps)


class _FakeSampler:
    def __init__(
        self, outputs: list[tuple[list[int], list[float], str]], *, with_replay: bool = False
    ) -> None:
        self._outputs = list(outputs)
        self._with_replay = with_replay
        self._calls = 0
        self.params: list[Any] = []

    def sample(self, *, prompt: object, num_samples: int, sampling_params: object) -> object:
        self.params.append(sampling_params)
        toks, lps, reason = self._outputs[self._calls]
        self._calls += 1
        replay = None
        if self._with_replay:
            sup = _make_support(toks)
            replay = SimpleNamespace(
                sampling_mask_ids=sup.ids,
                sampling_mask_offsets=sup.offsets,
                sampling_mask_logprobs=sup.logprobs,
                sampling_logprobs=[math.log(0.75)] * len(toks),
            )
        seq = SimpleNamespace(
            tokens=toks,
            logprobs=lps,
            stop_reason=reason,
            sequence_id=f"seq-{self._calls}",
            replay=replay,
        )
        resp = SimpleNamespace(sequences=[seq])

        class _Fut:
            async def result_async(self) -> SimpleNamespace:
                return resp

        return _Fut()


def test_finish_stops_immediately_and_v2_adds_budget_line(tmp_path: Path) -> None:
    build_sqlite_index(
        tmp_path / "lexical.sqlite3", [Document("f_1", "Acme · 10-K", "gold evidence fact")]
    )
    index = CorpusIndex(tmp_path)
    example = QueryExample(
        query_id="q1",
        text="Find gold fact",
        qrels={"f_1": 1},
        fact_groups=(FactGroup("fact1", ("f_1",), is_final_answer=True),),
    )

    # Trailing curate after finish MUST NOT execute.
    turn_text = (
        "Search, finish, then attempt illegal curate.</think>"
        "<tool_call>bm25_search<arg_key>query</arg_key><arg_value>gold evidence</arg_value></tool_call>"
        "<tool_call>finish</tool_call>"
        '<tool_call>curate<arg_key>document_ids</arg_key><arg_value>["f_1"]</arg_value></tool_call>'
        "<|observation|>"
    )
    sampler = _FakeSampler(
        [([100, 101, OBSERVATION_TOKEN_ID], [-0.1, -0.2, -0.05], "stop")], with_replay=True
    )
    traj = asyncio.run(
        run_single_episode(
            example=example,
            index=index,
            renderer=_FakeRenderer([turn_text]),
            sampling_client=sampler,
            harness=HarnessConfig(max_turns=10, max_tool_calls=10, filing_tools=True),
            turn_seed_fn=lambda t: derive_sample_seed(42, 0, 0, 0, t),
            require_sampling_support=True,
        )
    )
    assert traj.stop_reason == "finish"
    assert traj.curated_ids == []
    assert traj.reward == BAD_ENDING_REWARD
    assert traj.metrics["curate_calls"] == 0.0
    assert len(traj.turns[0].tool_responses) == 2
    assert traj.turns[0].tool_responses[0].startswith("[turn 1/10 | ctx ")
    assert sampler.params[0].top_k == 64
    assert traj.turns[0].sampling_support is not None
    assert traj.turns[0].gen_logprobs == pytest.approx([math.log(0.75)] * 3)

    # Tool-call cap preserves execution order before error responses.
    cap_text = (
        "Two searches with 1 remaining call.</think>"
        "<tool_call>bm25_search<arg_key>query</arg_key><arg_value>gold</arg_value></tool_call>"
        "<tool_call>bm25_search<arg_key>query</arg_key><arg_value>evidence</arg_value></tool_call>"
    )
    traj_cap = asyncio.run(
        run_single_episode(
            example=example,
            index=index,
            renderer=_FakeRenderer([cap_text]),
            sampling_client=_FakeSampler([([100, 101], [-0.2, -0.3], "stop")]),
            harness=HarnessConfig(max_turns=5, max_tool_calls=1, filing_tools=False),
        )
    )
    assert traj_cap.stop_reason == "max_tool_calls"
    assert json.loads(traj_cap.turns[0].tool_responses[0])["query"] == "gold"
    assert json.loads(traj_cap.turns[0].tool_responses[1]) == {
        "error": "maximum_tool_calls_reached"
    }


def test_xml_parser_flags_malformed_and_duplicate_calls() -> None:
    malformed = (
        "Trying</think>"
        "<tool_call>bm25_search<arg_key>query</arg_key><arg_value>a</arg_value>"
        "<arg_key>query</arg_key><arg_value>b</arg_value></tool_call>"
        "<tool_call>finish"
    )
    parsed = parse_glm_assistant_output(malformed)
    assert parsed.unclosed_tool_call is True
    assert parsed.duplicate_arg_keys == 1
    assert parsed.format_errors >= 2
    assert not parsed.tool_calls[0].canonical


def test_sqlite_infra_error_escapes_while_bad_args_return_json() -> None:
    class _BrokenIndex:
        def bm25_search(self, *args: object, **kwargs: object) -> list[object]:
            raise sqlite3.OperationalError("database disk image is malformed")

    session = SearchSession()
    executor = SearchToolExecutor(_BrokenIndex(), HarnessConfig(), session)  # type: ignore[arg-type]
    resp, stop = asyncio.run(executor.execute("bm25_search", {"query": 123}))
    assert not stop and json.loads(resp)["error"] == "ValueError"
    with pytest.raises(sqlite3.OperationalError, match="malformed"):
        asyncio.run(executor.execute("bm25_search", {"query": "revenue"}))


# ---------------------------------------------------------------------------
# 3. Fact-level F4/F1/curation-gap scoring and exact lower-cap context replay
# ---------------------------------------------------------------------------


def test_f4_f1_curation_gap_and_exact_context_replay(tmp_path: Path) -> None:
    groups = (
        FactGroup("f1", ("a1", "a2")),
        FactGroup("f2", ("b1",), is_final_answer=True),
        FactGroup("f3", ("c1",)),
    )
    qrels = {"a1": 1, "a2": 1, "b1": 1, "c1": 1}

    # Curating 2 of 3 facts plus 1 off-topic chunk: precision = 2/3, recall = 2/3, trajectory recall = 1.0.
    score = score_submission(["a1", "b1", "noise"], qrels, beta=4.0, fact_groups=groups)
    assert score.precision == pytest.approx(2 / 3)
    assert score.recall == pytest.approx(2 / 3)
    assert score.f1 == pytest.approx(2 / 3)
    assert score.f4 == pytest.approx(2 / 3)

    rew, metrics = compute_episode_reward(
        curated_ids=["a1", "b1", "noise"],
        encountered_ids=["a1", "b1", "c1", "noise"],
        qrels=qrels,
        fact_groups=groups,
        finished=True,
        invalid_curations=0,
        format_errors=0,
        cfg=RewardConfig(beta=4.0, penalize_empty_finish=True),
    )
    assert rew == pytest.approx(score.f4)
    assert metrics["trajectory_recall"] == pytest.approx(1.0)
    assert metrics["curation_gap"] == pytest.approx(1 / 3)

    rew_empty, m_empty = compute_episode_reward(
        curated_ids=[],
        encountered_ids=["a1"],
        qrels=qrels,
        fact_groups=groups,
        finished=True,
        invalid_curations=0,
        format_errors=0,
    )
    assert rew_empty == BAD_ENDING_REWARD
    assert m_empty["empty_curation"] == 1.0

    # Exact context-cap replay enforces the 64-token overflow guard and completion fit.
    ep = {
        "turns": [
            {
                "prompt_tokens": 1_000,
                "gen_tokens": 500,
                "curated_after": ["a1"],
                "encountered_new": ["a1"],
            },
            {
                "prompt_tokens": 40_000,
                "gen_tokens": 1_000,
                "curated_after": ["a1", "b1"],
                "encountered_new": ["b1"],
            },
            {
                "prompt_tokens": 49_100,
                "gen_tokens": 50,
                "curated_after": ["a1", "b1", "c1"],
                "encountered_new": ["c1"],
            },
        ],
        "metrics": {
            "f4": 1.0,
            "f1": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "trajectory_recall": 1.0,
        },
        "final_context_tokens": 49_150,
        "stop_reason": "finish",
    }
    assert capped_outcome(ep, 131_072) == (3, "")
    assert capped_outcome(ep, 49_152) == (2, "context_overflow")  # 49152 - 49100 < 64
    assert capped_outcome(ep, 40_500) == (1, "turn_truncated_by_cap")  # 40000 + 1000 > 40500

    # End-to-end analyze_context_caps scores curated_after at the cutoff turn.
    write_query_outputs(
        tmp_path,
        [
            {
                "query_id": "q1",
                "family_id": "1",
                "component_id": "1",
                "split": "dev",
                "tier": "dev_std32",
                "query": "sample query",
                "answer": "",
                "fact_groups": [
                    {"fact": "f1", "chunk_ids": ["a1"], "is_final_answer": False},
                    {"fact": "f2", "chunk_ids": ["b1"], "is_final_answer": False},
                    {"fact": "f3", "chunk_ids": ["c1"], "is_final_answer": True},
                ],
            }
        ],
    )
    res_path = tmp_path / "results.jsonl"
    res_path.write_text(
        json.dumps({"query_id": "q1", "num_facts": 3, "tries": [ep]}) + "\n", encoding="utf-8"
    )
    report = analyze_context_caps(res_path, tmp_path, "dev", caps=(49_152, 131_072))
    assert report["strata"]["all"]["caps"]["131072"]["f4"] == pytest.approx(1.0)
    assert report["strata"]["all"]["caps"]["49152"]["truncated_rate"] == pytest.approx(1.0)
    assert report["strata"]["all"]["caps"]["49152"]["recall"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# 4. Fixed global Dr. GRPO denominator invariance & single-datum multi-turn packing
# ---------------------------------------------------------------------------


def _make_traj(qid: str, reward: float, *, n_gen: int = 4, empty: bool = False) -> TrajectoryResult:
    turns = (
        []
        if empty
        else [
            TurnRecord(
                0,
                0,
                [10, 11, 12],
                [20 + i for i in range(n_gen)],
                [-0.5] * n_gen,
                "stop",
                f"seq-{qid}",
                0.1,
            )
        ]
    )
    return TrajectoryResult(
        query_id=qid,
        query="q",
        tier="train",
        num_facts=3,
        reward=reward,
        metrics={"f4": max(0.0, reward), "sample_surprisal": 0.5},
        stop_reason="finish",
        turns=turns,
        curated_ids=["d1"] if reward > 0 else [],
        encountered_ids=["d1"],
        aggregate_prompt_tokens=3,
        total_sampled_tokens=0 if empty else n_gen,
        final_context_tokens=3 + (0 if empty else n_gen),
        wall_time_s=0.1,
    )


def test_fixed_global_dr_grpo_denominator_invariant_to_drops_and_chunks() -> None:
    g_active = [
        _make_traj("q1_0", 0.2),
        _make_traj("q1_1", 0.6),
        _make_traj("q1_2", 0.4),
        _make_traj("q1_3", 0.8),
    ]
    g_const = [
        _make_traj("q2_0", 0.5),
        _make_traj("q2_1", 0.5),
        _make_traj("q2_2", 0.5),
        _make_traj("q2_3", 0.5),
    ]
    g_other = [
        _make_traj("q3_0", 0.1),
        _make_traj("q3_1", 0.9),
        _make_traj("q3_2", 0.5),
        _make_traj("q3_3", 0.5),
    ]

    kept_drop, m_drop = compute_dr_grpo_groups(
        [g_active, g_const], scheduled_groups=2, group_size=4, ref_action_tokens=100
    )
    kept_full, _ = compute_dr_grpo_groups(
        [g_active, g_other], scheduled_groups=2, group_size=4, ref_action_tokens=100
    )

    expected_denom = 2 * 4 * 100
    assert m_drop["global_denom"] == expected_denom
    assert m_drop["groups_dropped_constant"] == 1.0
    for (_, adv_a), (_, adv_b) in zip(kept_drop, kept_full[:4], strict=True):
        assert adv_a == pytest.approx(adv_b, abs=1e-12)

    chunks = plan_forward_backward_chunks(
        [100] * 8, [1024] * 8, max_chunk_tokens=250, max_chunk_datums=3
    )
    assert sorted(i for ch in chunks for i in ch) == list(range(8))
    token_grads = np.array([1.2, -0.7, 0.3, 2.1])
    total_single = sum(adv * token_grads.sum() for _, adv in kept_full)
    total_chunked = sum(sum(kept_full[i][1] * token_grads.sum() for i in ch) for ch in chunks)
    assert total_chunked == pytest.approx(total_single, abs=1e-12)

    # Incomplete groups fail closed instead of biasing the group mean.
    with pytest.raises(ValueError, match="incomplete/invalid"):
        compute_dr_grpo_groups(
            [[_make_traj("a", 0.8), _make_traj("b", -0.2, empty=True)]],
            scheduled_groups=1,
            group_size=2,
        )


def test_single_datum_prefix_preserving_packing_and_kl() -> None:
    lp75 = math.log(0.75)
    t0 = TurnRecord(
        0,
        0,
        [10, 11, 12, 13],
        [20, 21, OBSERVATION_TOKEN_ID],
        [lp75, lp75, lp75],
        "stop",
        "seq_0",
        0.1,
        sampling_support=_make_support([20, 21, OBSERVATION_TOKEN_ID]),
    )
    # Turn 1 has a 1-token completion (critical boundary case).
    t1 = TurnRecord(
        1, 7, [30, 31], [40], [lp75], "stop", "seq_1", 0.1, sampling_support=_make_support([40])
    )
    t2 = TurnRecord(
        2,
        10,
        [50, 51],
        [60, 61],
        [lp75, lp75],
        "stop",
        "seq_2",
        0.1,
        sampling_support=_make_support([60, 61]),
    )

    datum, gen_lps, keep_mask = pack_trajectory(
        [t0, t1, t2], advantage=0.25, include_sampling_support=True, include_loss_weights=True
    )
    assert datum.model_input.length == 13
    weights = datum.loss_fn_inputs["weights"].to_numpy()
    advs = datum.loss_fn_inputs["advantages"].to_numpy()
    targets = datum.loss_fn_inputs["target_tokens"].to_numpy()
    offsets = datum.loss_fn_inputs["sampling_mask_offsets"].to_numpy()
    mask_ids = datum.loss_fn_inputs["sampling_mask_ids"].to_numpy()
    mask_lps = datum.loss_fn_inputs["sampling_mask_logprobs"].to_numpy()
    assert np.array_equal(weights == 1.0, keep_mask)
    assert np.all(advs[~keep_mask] == 0.0)
    assert np.allclose(advs[keep_mask], 0.25)
    assert len(gen_lps) == 6
    assert len(offsets) == len(targets) + 1
    assert offsets[0] == 0 and offsets[-1] == len(mask_ids) == len(mask_lps) == 12
    assert datum.loss_fn_inputs["sampling_mask_ids"].dtype == "int64"
    assert datum.loss_fn_inputs["sampling_mask_offsets"].dtype == "int64"
    assert datum.loss_fn_inputs["sampling_mask_logprobs"].dtype == "float32"
    for pos, is_gen in enumerate(keep_mask):
        width = int(offsets[pos + 1] - offsets[pos])
        if is_gen:
            assert width == 2 and mask_ids[offsets[pos]] == targets[pos]
        else:
            assert width == 0

    trainer_lps = np.zeros(13, dtype=np.float64)
    trainer_lps[keep_mask] = np.asarray(gen_lps) + 0.1
    assert compute_sampler_trainer_kl([gen_lps], [trainer_lps], [keep_mask]) == pytest.approx(0.005)

    # Prefix break, missing support, and nonfinite logprobs fail closed.
    bad_offset = TurnRecord(
        1, 99, [30, 31], [40], [lp75], "stop", "seq_1", 0.1, sampling_support=_make_support([40])
    )
    with pytest.raises(ValueError, match="Prefix break"):
        pack_trajectory([t0, bad_offset], advantage=0.1, include_sampling_support=True)
    no_support = TurnRecord(0, 0, [10, 11], [20], [lp75], "stop", "seq_0", 0.1)
    with pytest.raises(ValueError, match="missing sampling_support"):
        pack_trajectory([no_support], advantage=0.1, include_sampling_support=True)
    bad_lp = TurnRecord(0, 0, [10, 11], [20], [float("nan")], "stop", "seq_0", 0.1)
    with pytest.raises(ValueError, match="nonfinite"):
        pack_trajectory([bad_lp], advantage=0.1, include_sampling_support=False)


def test_rollout_sampler_factory_and_replay_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_client = SimpleNamespace(tag="stock-tinker-client")

    class _FakeService:
        def __init__(self) -> None:
            self.paths: list[str] = []

        async def create_sampling_client_async(self, *, model_path: str) -> SimpleNamespace:
            self.paths.append(model_path)
            return raw_client

    service = _FakeService()

    # Plain importance sampling works with stock Tinker alone when spindle is absent.
    monkeypatch.setattr(train_mod, "spindle", None)
    plain = asyncio.run(
        _make_rollout_sampler(
            service,  # type: ignore[arg-type]
            sampler_path="tinker://weights/u0",
            loss="importance_sampling",
        )
    )
    assert plain is raw_client

    # score_centered fails fast with an actionable error when modal-spindle is absent.
    with pytest.raises(RuntimeError, match="score-centered"):
        asyncio.run(
            _make_rollout_sampler(
                service,  # type: ignore[arg-type]
                sampler_path="tinker://weights/u0",
                loss="score_centered",
            )
        )

    # With spindle.sample_with_replay available, capture flows end-to-end into packed datums.
    captured_calls: list[dict[str, Any]] = []

    def _fake_sample_with_replay(
        client: object,
        prompt: object,
        *,
        sampling_params: object,
        num_samples: int = 1,
        return_sampling_probabilities: bool = False,
        **extra: object,
    ) -> object:
        captured_calls.append(
            {
                "client": client,
                "num_samples": num_samples,
                "return_sampling_probabilities": return_sampling_probabilities,
                "extra": extra,
                "top_k": getattr(sampling_params, "top_k", None),
            }
        )
        toks = [100, 101, OBSERVATION_TOKEN_ID]
        sup = _make_support(toks)
        replay = SimpleNamespace(
            sampling_mask_ids=sup.ids,
            sampling_mask_offsets=sup.offsets,
            sampling_mask_logprobs=sup.logprobs,
            sampling_logprobs=[math.log(0.75)] * len(toks),
        )
        resp = SimpleNamespace(
            sequences=[
                SimpleNamespace(tokens=toks, logprobs=None, stop_reason="stop", replay=replay)
            ]
        )

        class _Fut:
            async def result_async(self) -> SimpleNamespace:
                return resp

        return _Fut()

    monkeypatch.setattr(
        train_mod, "spindle", SimpleNamespace(sample_with_replay=_fake_sample_with_replay)
    )
    wrapped = asyncio.run(
        _make_rollout_sampler(
            service,  # type: ignore[arg-type]
            sampler_path="tinker://weights/u1",
            loss="score_centered",
        )
    )
    assert isinstance(wrapped, ReplaySamplingClient)

    build_sqlite_index(tmp_path / "lexical.sqlite3", [Document("f_1", "Acme · 10-K", "gold fact")])
    example = QueryExample(
        query_id="q1",
        text="Find gold fact",
        qrels={"f_1": 1},
        fact_groups=(FactGroup("fact1", ("f_1",), is_final_answer=True),),
    )
    turn_text = "Done.</think><tool_call>finish</tool_call><|observation|>"
    traj = asyncio.run(
        run_single_episode(
            example=example,
            index=CorpusIndex(tmp_path),
            renderer=_FakeRenderer([turn_text]),
            sampling_client=wrapped,
            harness=HarnessConfig(max_turns=4, max_tool_calls=4, filing_tools=False),
            require_sampling_support=True,
        )
    )
    assert len(captured_calls) == 1
    assert captured_calls[0]["client"] is raw_client
    assert captured_calls[0]["return_sampling_probabilities"] is True
    assert captured_calls[0]["top_k"] == 64
    assert "return_routed_experts" not in captured_calls[0]["extra"]
    datum, gen_lps, _ = pack_trajectory(
        traj.turns, advantage=0.1, include_sampling_support=True, include_loss_weights=True
    )
    assert len(gen_lps) == 3
    assert datum.loss_fn_inputs["sampling_mask_offsets"].to_numpy()[-1] == 6


def test_prepare_output_dir_guard_and_staged_replacement(tmp_path: Path) -> None:
    out_dir = tmp_path / "sec_dataset"
    out_dir.mkdir()
    sentinel = out_dir / "dataset.json"
    sentinel.write_text('{"version": "old"}\n', encoding="utf-8")

    # prepare_sec_dataset refuses populated output directories unless overwrite=True.
    with pytest.raises(FileExistsError, match="--overwrite"):
        prepare_sec_dataset(tmp_path / "raw", out_dir, download=False, overwrite=False)
    assert sentinel.read_text(encoding="utf-8") == '{"version": "old"}\n'

    # An interrupted rebuild with overwrite=True preserves the existing dataset and cleans staging.
    def _failing_populate(stage: Path) -> dict[str, Any]:
        (stage / "partial.txt").write_text("incomplete", encoding="utf-8")
        raise RuntimeError("interrupted index build")

    with pytest.raises(RuntimeError, match="interrupted"):
        materialize_dataset_dir(out_dir, _failing_populate, overwrite=True)
    assert sentinel.read_text(encoding="utf-8") == '{"version": "old"}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["sec_dataset"]

    # A successful rebuild with overwrite=True swaps atomically and leaves no staging leftovers.
    def _good_populate(stage: Path) -> dict[str, Any]:
        (stage / "dataset.json").write_text('{"version": "new"}\n', encoding="utf-8")
        return {"documents": 1}

    meta = materialize_dataset_dir(out_dir, _good_populate, overwrite=True)
    assert meta == {"documents": 1}
    assert sentinel.read_text(encoding="utf-8") == '{"version": "new"}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["sec_dataset"]


def test_make_figures_replay_schema_parity_and_missing_input_errors(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import make_figures

    # Native eval.py replay output (`f4_loss_vs_top`) loads cleanly alongside legacy `f4_loss_vs_131072`.
    write_query_outputs(
        tmp_path,
        [
            {
                "query_id": "q7",
                "family_id": "7",
                "component_id": "7",
                "split": "dev",
                "tier": "dev_std32",
                "query": "seven-fact query",
                "answer": "",
                "fact_groups": [
                    {"fact": f"f{i}", "chunk_ids": [f"c{i}"], "is_final_answer": i == 6}
                    for i in range(7)
                ],
            }
        ],
    )
    ep = {
        "turns": [
            {
                "prompt_tokens": 1_000,
                "gen_tokens": 500,
                "curated_after": ["c0", "c1"],
                "encountered_new": ["c0", "c1"],
            },
            {
                "prompt_tokens": 50_000,
                "gen_tokens": 500,
                "curated_after": ["c0", "c1", "c2", "c3", "c4", "c5", "c6"],
                "encountered_new": ["c2", "c3", "c4", "c5", "c6"],
            },
        ],
        "metrics": {
            "f4": 1.0,
            "f1": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "trajectory_recall": 1.0,
        },
        "final_context_tokens": 50_500,
        "stop_reason": "finish",
    }
    res_path = tmp_path / "results.jsonl"
    res_path.write_text(
        json.dumps({"query_id": "q7", "num_facts": 7, "tries": [ep]}) + "\n", encoding="utf-8"
    )
    replay_report = analyze_context_caps(res_path, tmp_path, "dev")
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    (replay_dir / "truncation_dev64.json").write_text(json.dumps(replay_report), encoding="utf-8")
    (replay_dir / "truncation_train7.json").write_text(json.dumps(replay_report), encoding="utf-8")
    loaded = make_figures._load_replay_data(replay_dir)
    assert loaded["dev_all_loss_49k"] > 0.0
    assert loaded["dev_all_loss_64k"] == pytest.approx(0.0)

    # Explicitly passed directories missing expected files raise FileNotFoundError instead of falling back.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        make_figures._load_stability_data(empty_dir)
    with pytest.raises(FileNotFoundError):
        make_figures._load_harness_data(empty_dir)
    with pytest.raises(FileNotFoundError):
        make_figures._load_replay_data(empty_dir)
    with pytest.raises(FileNotFoundError):
        make_figures._load_test64_arms(empty_dir, None)
    with pytest.raises(FileNotFoundError):
        make_figures._load_test64_arms(None, empty_dir)


# ---------------------------------------------------------------------------
# 5. Leak-free splits, fail-closed tier validation, and paired statistics
# ---------------------------------------------------------------------------


def test_leak_free_splits_and_fail_closed_tier_selection() -> None:
    rows: list[dict[str, Any]] = []
    for fid in range(160):
        for fc_idx, fc in enumerate((3, 5, 7)):
            rows.append(
                {
                    "query_id": f"{fid}_{fc_idx}",
                    "family_id": str(fid),
                    "query": f"Distinct synthetic filing question number {fid} requiring {fc} facts",
                    "answer": str(fid),
                    "fact_groups": [
                        {
                            "fact": f"fact {j}",
                            "chunk_ids": [f"fil{fid}_{fc_idx}_{j}"],
                            "is_final_answer": j == fc - 1,
                        }
                        for j in range(fc)
                    ],
                }
            )
    selected, stats = select_queries_disjoint(
        rows, train_size=64, dev_size=32, test_size=32, seed=42
    )
    assert (
        stats["selected_dev"] == 32
        and stats["selected_test"] == 32
        and stats["selected_train"] == 64
    )
    report = audit_splits(selected, raw_query_rows=rows)
    for ov in report.values():
        assert ov["shared_query_ids"] == 0
        assert ov["shared_components"] == 0
        assert ov["shared_gold_chunks"] == 0

    # Injecting one test row into train fails closed immediately.
    leaked = dict(next(r for r in selected if r["split"] == "test"))
    leaked["split"] = "train"
    with pytest.raises(ValueError, match="Split leakage detected"):
        audit_splits([*selected, leaked], raw_query_rows=rows)

    meta = {
        "eval_32_ids": [f"d{i}" for i in range(32)],
        "dev_64_ids": [f"d{i}" for i in range(64)],
        "test_64_ids": [f"t{i}" for i in range(64)],
    }
    assert resolve_eval_selection(meta, split="dev", tier_filter="dev_std64") == (
        "dev",
        set(meta["dev_64_ids"]),
    )
    assert resolve_eval_selection(meta, split="test", tier_filter="test64") == (
        "test",
        set(meta["test_64_ids"]),
    )
    for bad_split, bad_tier in (
        ("dev", "unknown_tier"),
        ("dev", "test64"),
        ("test", "dev_std64"),
        ("val", ""),
    ):
        with pytest.raises(ValueError):
            resolve_eval_selection(meta, split=bad_split, tier_filter=bad_tier)


def test_paired_bootstrap_signflip_mcnemar_and_holm() -> None:
    before = [0.2, 0.3, 0.4, 0.5, 0.1, 0.6, 0.2, 0.3]
    after = [x + 0.15 for x in before]
    diff, lo, hi = paired_bootstrap_ci(before, after, n_resamples=2_000, seed=7)
    assert diff == pytest.approx(0.15)
    assert lo == pytest.approx(0.15) and hi == pytest.approx(0.15)
    assert paired_signflip_p(before, after) == pytest.approx(2 / (2**8))

    gained, lost, p_mc = exact_mcnemar_p(
        [False, False, False, False, False, False, True, True],
        [True, True, True, True, True, True, True, True],
    )
    assert (gained, lost) == (6, 0)
    assert p_mc == pytest.approx(2 * (0.5**6))

    adj = holm_bonferroni({"h1": 0.01, "h2": 0.04, "h3": 0.20})
    assert adj == {"h1": pytest.approx(0.03), "h2": pytest.approx(0.08), "h3": pytest.approx(0.20)}
