from __future__ import annotations

import hashlib
import math
from itertools import combinations

import numpy as np
import pytest
import tinker

from benchmark import (
    LEVELS,
    SIZES,
    build_splits,
    counting_key,
    grade,
    make_problem,
    prompt_digest,
)
from probes import (
    TIERS,
    forgetting_scores,
    physical_counts,
    route_counts,
    shared_factor_norm,
    weighted_overlap,
)
from train import rollout_datum


def test_fixed_splits_have_no_prompt_or_reflected_counting_overlap() -> None:
    splits = build_splits()
    assert {name: len(rows) for name, rows in splits.items()} == SIZES
    for name, rows in splits.items():
        for family in LEVELS:
            assert sum(p.family == family for p in rows) == SIZES[name] // len(LEVELS)
    for left, right in combinations(splits.values(), 2):
        assert {prompt_digest(p.prompt) for p in left}.isdisjoint(
            prompt_digest(p.prompt) for p in right
        )
    test, val, train = (
        {key for p in splits[name] if (key := counting_key(p)) is not None}
        for name in ("test", "val", "train")
    )
    assert train.isdisjoint(test | val)
    assert test.isdisjoint(val)
    bad = make_problem("train", "count", 4, 98)
    held_out = make_problem("test", "count", 4, 58)
    assert counting_key(bad) == counting_key(held_out)
    assert bad not in splits["train"]
    assert held_out in splits["test"]


def test_deterministic_generators() -> None:
    for family, levels in LEVELS.items():
        problem = make_problem("test", family, levels[0], 0)
        assert problem == make_problem("test", family, levels[0], 0)
        assert problem.prompt != make_problem("other", family, levels[0], 0).prompt
    digest = hashlib.sha256()
    for split, problems in build_splits().items():
        for problem in problems:
            digest.update(
                f"{split}\t{problem.id}\t{prompt_digest(problem.prompt)}\n".encode()
            )
    assert (
        digest.hexdigest()
        == "ef868c8c02adb21507e14e609beaab2dd1eb001b49363d71d6068f3c18772f46"
    )


@pytest.mark.parametrize("family", LEVELS)
def test_grade_after_thinking(family: str) -> None:
    problem = make_problem("test", family, LEVELS[family][0], 0)
    answer = f"Answer: {problem.answer}"
    assert grade(problem, f"deliberation</think>\nAnswer: 999999\n**{answer}**<|user|>")
    assert grade(problem, answer, require_thinking=False)
    assert not grade(problem, f"deliberation\n{answer}")
    assert not grade(problem, f"{answer}</think>\nAnswer: 999999")
    assert not grade(problem, f"</think>\n{answer} unrelated")


def test_forward_and_loop_passes_pool_before_normalization() -> None:
    train = np.zeros((103, 256), dtype=np.int64)
    train[:, 0] = 1
    train[51:79, 0], train[51:79, 1] = 0, 2
    probe = train.copy()
    probe[23:51], probe[51:79] = train[51:79], train[23:51]
    pooled = physical_counts(train)
    assert pooled.shape == (75, 256)
    np.testing.assert_array_equal(pooled[23:51, :2], np.tile([1, 2], (28, 1)))
    assert pooled.sum() == train.sum()
    disjoint = np.roll(probe, 2, axis=-1)
    np.testing.assert_allclose(
        weighted_overlap(train, np.stack([probe, disjoint])), [1.0, 0.0]
    )


def test_routed_experts_ignore_dense_slots() -> None:
    routes = np.broadcast_to(np.arange(8), (2, 106, 8)).copy()
    routes[:, :3] = -1
    routes[1, 26] += 8
    counts = route_counts(routes)
    assert counts.shape == (103, 256)
    np.testing.assert_array_equal(counts[23, :16], np.ones(16))
    np.testing.assert_array_equal(counts.sum(axis=1), np.full(103, 16))


def test_five_tiers_pool_baseline_bits() -> None:
    baseline = {
        "train": np.array([16.0, 4.0]),
        **{tier: np.array([2.0, 8.0]) for tier in TIERS},
    }
    current = baseline | {"train": np.array([6.0, 4.0]), "tier2": np.array([3.0, 8.0])}
    result = forgetting_scores(baseline, current)
    assert result["memorized_fraction"] == 0.5
    assert result["tiers"]["tier2"]["fractional_forgetting"] == 0.1
    assert result["tiers"]["tier2"]["F_over_L"] == 0.2
    assert result["tiers"]["tier2"]["forgotten_bits"] == pytest.approx(1 / math.log(2))
    assert list(result["tiers"]) == list(TIERS)
    assert forgetting_scores(baseline, baseline)["tiers"]["tier1"]["F_over_L"] is None


def test_shared_factor_norm_matches_dense_product() -> None:
    a = np.array([[[1, 2, -3], [2, 1, 0]], [[3, -1, 0], [1, 0, 1]]])
    b = np.array([[2, 1], [3, 4], [1, 3], [-1, 2]])
    measured, prediction = shared_factor_norm(a, b, alpha=32)
    np.testing.assert_allclose(measured, np.linalg.norm(16 * (b @ a), axis=(1, 2)))
    assert prediction == pytest.approx(16 * np.linalg.norm(b) / math.sqrt(3))
    one = np.full((1, 3), 1 / 3)
    actual, expected = shared_factor_norm(one, b[:, :1], alpha=32)
    assert actual == pytest.approx(expected)


def test_score_centered_shifts_tokens_and_provenance() -> None:
    sequence = tinker.types.SampledSequence(
        stop_reason="stop",
        sequence_id="sample",
        tokens_np=np.array([31, 32], dtype=np.int32),
        logprobs_np=np.array([-2.0, -1.0], dtype=np.float32),
    )
    datum = rollout_datum([11, 12, 13], sequence, advantage=0.5)
    assert datum.model_input.to_ints() == [11, 12, 13, 31]
    assert datum.loss_fn_inputs["target_tokens"].to_numpy().tolist() == [12, 13, 31, 32]
    assert datum.loss_fn_inputs["weights"].to_numpy().tolist() == [0, 0, 1, 1]
    assert datum.loss_fn_inputs["logprobs"].to_numpy().tolist() == [0, 0, -2, -1]
    assert datum.loss_fn_inputs["advantages"].to_numpy().tolist() == [
        0,
        0,
        0.5 / 262144,
        0.5 / 262144,
    ]
    assert datum.model_input_spans is not None
    assert datum.loss_fn_input_spans is not None
    assert [(span.offset, span.length) for span in datum.model_input_spans] == [
        (0, 3),
        (0, 1),
    ]
    assert [(span.offset, span.length) for span in datum.loss_fn_input_spans] == [
        (1, 2),
        (0, 2),
    ]
