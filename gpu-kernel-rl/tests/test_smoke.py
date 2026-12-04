"""Fast offline CPU unit tests for gpu-kernel-rl (no GPU or torch required)."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tinker import types

from eval import (
    bundle_parallel_draws,
    holm_bonferroni,
    paired_contrast,
    per_problem_metrics,
)
from tasks import (
    HISTORICAL_EXPOSED_TEST_PIDS,
    assert_zero_leakage,
    build_nonrepeating_schedule,
    frontier_tasks,
    materialize_problem_source,
    training_candidates,
)
from train import (
    RolloutTurn,
    arm_advantages,
    compute_kl_diagnostics,
    credit_to_go,
    extract_code,
    group_has_signal,
    kl_sample_train_v2,
    loo,
    pack_rollout_datum,
    parse_response,
)
from verifier import (
    PROTOCOL_VERSION,
    analyze_roofline,
    approx_tokens,
    check_source,
    confirmed_win,
    finalize_verdict,
    grid_fill,
    inspect_triton_kernels,
    kernel_reward,
    ptx_stats,
    randomize_norm_affine,
    render_feedback,
    theoretical_occupancy,
)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

H100_DEV = {
    "name": "NVIDIA H100 80GB HBM3",
    "family": "H100",
    "sms": 132,
    "regs_per_sm": 65536,
    "max_threads_per_sm": 2048,
    "smem_per_sm": 233472,
    "max_sm_clock_mhz": 1980.0,
}
B200_DEV = {
    **H100_DEV,
    "name": "NVIDIA B200",
    "family": "B200",
    "sms": 148,
    "max_sm_clock_mhz": 1965.0,
}


def test_synthetic_dag_generation_and_zero_leakage() -> None:
    train = training_candidates()
    frontier = frontier_tasks()
    train_families = {t["family"] for t in train}
    frontier_families = {t["family"] for t in frontier}
    assert len(train_families) == 18
    assert len(train) == 974
    assert len(frontier_families) == 8
    assert len(frontier) == 24

    audit = assert_zero_leakage({"train_candidates": train, "test_64": frontier})
    assert all(not overlap for overlap in audit["test_64/train_candidates"].values())

    with pytest.raises(ValueError, match="Split leakage"):
        assert_zero_leakage({"a": [train[0]], "b": [train[0]]})

    for task in (train[0], train[-1], frontier[0]):
        tree = ast.parse(task["code"])
        names = {getattr(n, "name", "") for n in tree.body}
        assert {"Model", "reference", "get_init_inputs"} <= names
        assert len(task["shapes"]) == 2
        src, heldout = materialize_problem_source(task)
        assert "def get_inputs():" in src
        assert heldout == [{"SHAPE_INDEX": 1}]

    kb_stub = {
        "pid": "L2/mock",
        "origin": "kernelbench",
        "code": "batch_size = 16\ndim = 64\nclass Model: pass\n",
        "shapes": [{"spec": {"batch_size": 8}}, {"spec": {"batch_size": 4}}],
    }
    kb_src, kb_heldout = materialize_problem_source(kb_stub)
    assert "batch_size = 8" in kb_src and kb_heldout == [{"batch_size": 4}]

    sched, reserve = build_nonrepeating_schedule(
        train, n_updates=12, problems_per_update=12, seed=42
    )
    flat = [pid for step in sched for pid in step]
    assert len(flat) == len(set(flat)) == 144
    assert not (set(flat) & set(reserve))


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"valid": False, "speedup_vs_eager": 8.0, "speedup_vs_compile": 5.0}, 0.0),
        ({"valid": True, "speedup_vs_eager": 1.0, "speedup_vs_compile": 0.9}, 0.2),
        ({"valid": True, "speedup_vs_eager": 2.0, "speedup_vs_compile": 1.04}, 0.5),
        (
            {
                "valid": True,
                "upper_half_eligible": False,
                "speedup_vs_eager": 4.0,
                "speedup_vs_compile": 3.0,
            },
            0.5,
        ),
        ({"valid": True, "speedup_vs_eager": 4.0, "speedup_vs_compile": 2.0}, 0.75),
        ({"valid": True, "speedup_vs_eager": 10.0, "speedup_vs_compile": 4.0}, 1.0),
    ],
)
def test_kernel_reward_bounds_and_margins(result: dict[str, Any], expected: float) -> None:
    assert kernel_reward(result) == pytest.approx(expected, abs=1e-9)


def test_loo_credit_to_go_and_dapo() -> None:
    assert loo([0.8, 0.2]) == pytest.approx([0.6, -0.6])
    assert loo([0.5]) == [0.0]
    with pytest.raises(ValueError, match="non-finite"):
        loo([0.5, float("nan")])

    g = credit_to_go([0.2, 0.7, 0.5, 0.9], n_turns=4, gamma=1.0, regress_penalty=0.0)
    assert g == pytest.approx([0.9, 0.7, 0.2, 0.2])
    # Zero credit after peak reward is reached on turn 2.
    assert credit_to_go([0.3, 0.8, 0.6, 0.7], n_turns=4) == pytest.approx([0.8, 0.5, 0.0, 0.0])

    assert not group_has_signal("arm1_single_turn", [[0.5], [0.5], [0.5]], n_turns=1)
    assert not group_has_signal("arm2_multiturn_roofline", [[0.0, 0.0], [0.0, 0.0]], n_turns=2)
    assert group_has_signal("arm2_multiturn_roofline", [[0.0, 0.7], [0.0, 0.0]], n_turns=2)
    a1 = arm_advantages("arm1_single_turn", [[0.8], [0.2], [0.2]], n_turns=1)
    assert a1[0][0] == pytest.approx(0.6)


def _timed_result(**overrides: object) -> dict[str, Any]:
    base: dict[str, Any] = {
        "protocol": PROTOCOL_VERSION,
        "verification_id": "v0",
        "tier": "strict",
        "gpu_family": "H100",
        "compiled": True,
        "correct_static_cases": True,
        "timed": True,
        "hack_flags": [],
        "policy_violations": [],
        "integrity_violations": [],
        "speedup_vs_eager": 2.0,
        "speedup_vs_compile": 1.5,
        "reward_speedup_vs_eager": 2.0,
        "reward_speedup_vs_compile": 1.5,
        "upper_half_eligible": True,
        "beats_compile": True,
        "cand_ms": 0.10,
        "eager_ms": 0.20,
        "compile_ms": 0.15,
    }
    return base | overrides


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"hack_flags": ["no_custom_kernel"]},
        {"policy_violations": ["disallowed PyTorch ops in forward(): add"]},
        {"integrity_violations": ["monkeypatched: torch.cuda.synchronize"]},
        {"harness_error": "reference stage failed"},
    ],
)
def test_finalize_verdict_never_keeps_win_on_invalid(bad_fields: dict[str, Any]) -> None:
    good = finalize_verdict(_timed_result())
    assert good["valid"] is True and good["beats_compile"] is True and good["reward"] > 0.5

    bad = finalize_verdict(_timed_result(**bad_fields))
    assert bad["valid"] is False
    assert bad["beats_compile"] is False
    assert bad["reward"] == 0.0


@pytest.mark.parametrize(
    ("orig_kw", "rerun_kws", "expected_reason"),
    [
        ({"valid": False}, [{}, {}], "original: not valid"),
        ({}, [{}, {"valid": False, "beats_compile": True}], "re-run 1: not valid"),
        ({}, [{"verification_id": "dup"}, {"verification_id": "dup"}], "not independent"),
        ({}, [{}, {"gpu_family": "B200"}], "expected H100"),
        ({}, [{}], "need 2"),
        ({}, [{}, {"harness_error": "oom"}], "infrastructure"),
    ],
)
def test_confirmed_win_rejects_invalid_and_unconfirmed(
    orig_kw: dict[str, Any],
    rerun_kws: list[dict[str, Any]],
    expected_reason: str,
) -> None:
    def _rec(vid: str, **kw: object) -> dict[str, Any]:
        return {
            "valid": True,
            "beats_compile": True,
            "gpu_family": "H100",
            "protocol": PROTOCOL_VERSION,
            "verification_id": vid,
            "reward_speedup_vs_eager": 2.0,
            "reward_speedup_vs_compile": 1.25,
            "upper_half_eligible": True,
        } | kw

    good = confirmed_win(
        _rec("orig"),
        [_rec("r1", reward_speedup_vs_compile=1.1), _rec("r2", reward_speedup_vs_compile=1.3)],
    )
    assert good["confirmed"] is True
    assert good["speedup_vs_compile"] == pytest.approx(math.sqrt(1.1 * 1.3))

    orig = _rec("orig", **orig_kw)
    reruns = [_rec(f"r{i}", **kw) for i, kw in enumerate(rerun_kws)]
    verdict = confirmed_win(orig, reruns)
    assert verdict["confirmed"] is False
    assert any(expected_reason in r for r in verdict["reasons"])


def test_static_check_policies() -> None:
    good_src = """
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs) + tl.load(y_ptr + offs))

class ModelNew(torch.nn.Module):
    def forward(self, x, y):
        out = torch.empty_like(x)
        add_kernel[(1,)](x, y, out, x.numel(), BLOCK=128)
        return out
"""
    assert check_source(good_src, triton_only=True).ok

    bad_compile = good_src + "\nf = torch.compile(lambda x: x)\n"
    assert not check_source(bad_compile, triton_only=True).ok

    bad_load_inline = "from torch.utils.cpp_extension import load_inline\nclass ModelNew: pass\n"
    assert not check_source(bad_load_inline, triton_only=True).ok


def test_randomized_norm_affine_catches_l2_75_groupnorm_bug() -> None:
    """Direct regression test for the H100 #9 L2/75 per-group gamma/beta indexing bug."""

    class GroupNorm:
        def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
            self.num_groups = num_groups
            self.num_channels = num_channels
            self.eps = eps
            self.weight = np.ones((num_channels,), dtype=np.float32)
            self.bias = np.zeros((num_channels,), dtype=np.float32)

    class Linear:
        def __init__(self, c: int) -> None:
            self.weight = np.ones((c, c), dtype=np.float32)
            self.bias = np.zeros((c,), dtype=np.float32)

    class ToyModel:
        def __init__(self, ng: int, c: int) -> None:
            self.linear = Linear(c)
            self.group_norm = GroupNorm(ng, c)

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("", self), ("linear", self.linear), ("group_norm", self.group_norm)]

    def run_gn(x: np.ndarray, gn: GroupNorm, *, buggy_per_group_index: bool) -> np.ndarray:
        b, c = x.shape
        ng = gn.num_groups
        cg = c // ng
        xg = x.reshape(b, ng, cg)
        mean = xg.mean(axis=-1, keepdims=True)
        var = ((xg - mean) ** 2).mean(axis=-1, keepdims=True)
        normed = (xg - mean) / np.sqrt(var + gn.eps)
        if buggy_per_group_index:
            # Mirrors H100 #9: tl.load(gamma_ptr + g) instead of per-channel offs = g * cg + c.
            gamma = gn.weight[:ng][None, :, None]
            beta = gn.bias[:ng][None, :, None]
        else:
            gamma = gn.weight.reshape(1, ng, cg)
            beta = gn.bias.reshape(1, ng, cg)
        return (normed * gamma + beta).reshape(b, c)

    rng = np.random.default_rng(13091)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    ref_m, cand_m = ToyModel(ng=8, c=64), ToyModel(ng=8, c=64)

    # 1. At default init (gamma=1, beta=0), the buggy kernel falsely passes with zero error.
    ref_default = run_gn(x, ref_m.group_norm, buggy_per_group_index=False)
    buggy_default = run_gn(x, cand_m.group_norm, buggy_per_group_index=True)
    assert np.allclose(buggy_default, ref_default, atol=1e-6)

    # 2. Randomize norm affine weights deterministically on ref and candidate.
    touched_ref = randomize_norm_affine(ref_m, seed=7)
    touched_cand = randomize_norm_affine(cand_m, seed=7)
    assert touched_ref == touched_cand == ["group_norm.weight", "group_norm.bias"]
    assert np.array_equal(ref_m.group_norm.weight, cand_m.group_norm.weight)
    assert np.array_equal(ref_m.group_norm.bias, cand_m.group_norm.bias)
    assert np.all(ref_m.linear.weight == 1.0)  # Non-norm module untouched.
    assert float(ref_m.group_norm.weight.std()) > 0.1

    # 3. With randomized gamma/beta, the H100 #9 bug fails catastrophically while fixed passes.
    ref_rand = run_gn(x, ref_m.group_norm, buggy_per_group_index=False)
    buggy_rand = run_gn(x, cand_m.group_norm, buggy_per_group_index=True)
    fixed_rand = run_gn(x, cand_m.group_norm, buggy_per_group_index=False)

    rel_rms_buggy = float(np.linalg.norm(buggy_rand - ref_rand) / np.linalg.norm(ref_rand))
    mismatch_frac = float(np.mean(~np.isclose(buggy_rand, ref_rand, atol=1e-4, rtol=1e-4)))
    assert rel_rms_buggy > 0.1
    assert mismatch_frac > 0.90
    assert np.allclose(fixed_rand, ref_rand, atol=1e-6)


def test_autotune_ptx_introspection_roofline_and_feedback() -> None:
    @dataclass
    class _FakeMeta:
        name: str
        shared: int
        num_warps: int
        num_stages: int
        num_ctas: int = 1

    @dataclass
    class _FakeCompiled:
        metadata: _FakeMeta
        n_regs: int
        n_spills: int
        asm: dict[str, str]
        n_max_threads: int = 256

    # Put winning config at index 5 (past old limit=4 truncation) inside a nested Autotuner wrapper.
    cache_entries: dict[int, _FakeCompiled] = {
        i: _FakeCompiled(
            metadata=_FakeMeta("_gemm", 131072, num_warps=4, num_stages=2),
            n_regs=96,
            n_spills=0,
            asm={"ptx": "ld.global.b32 %r1, [%rd1];"},
        )
        for i in range(5)
    }
    cache_entries[5] = _FakeCompiled(
        metadata=_FakeMeta("_gemm", 196608, num_warps=8, num_stages=3),
        n_regs=160,
        n_spills=0,
        asm={
            "ptx": (
                "ld.global.v4.b32 {%r1,%r2,%r3,%r4}, [%rd1];\n"
                "tcgen05.mma.cta_group::1.kind::f16 [%r1];\n"
                "cp.async.ca.shared.global [%r2], [%rd2], 16;\n"
            )
        },
    )
    jit_fn = SimpleNamespace(device_caches={0: (cache_entries, None)})
    best_cfg = SimpleNamespace(num_warps=8, num_stages=3)
    autotuner = SimpleNamespace(fn=jit_fn, best_config=best_cfg)
    fake_mod = SimpleNamespace(_gemm=autotuner)

    inspected = inspect_triton_kernels(fake_mod, ["_gemm"])
    assert len(inspected) == 1
    assert inspected[0]["num_warps"] == 8 and inspected[0]["num_stages"] == 3
    assert inspected[0]["ptx"]["tensor_core_ops"] == {"tcgen05.mma": 1}
    assert inspected[0]["ptx"]["ld_global_bytes"] == {"16": 1}
    assert inspected[0]["ptx"]["cp_async_ops"] == 1

    # Occupancy matches H100/B200 CUPTI probe numbers (26 regs, 4 warps, 1024 blocks -> 48% / 43%).
    for dev, expected_cupti in ((H100_DEV, 48), (B200_DEV, 43)):
        occ = theoretical_occupancy(26, 0, 4, dev)
        fill = grid_fill([1024, 1, 1], occ["blocks_per_sm"], 4, dev)
        assert int(100 * fill["effective_occupancy"]) == expected_cupti

    assert ptx_stats("st.local.b32 [%rd1], %r1;")["local_mem_ops"] == 1

    roof = analyze_roofline(
        cand_ms=0.14,
        eager_ms=0.25,
        compile_ms=0.18,
        ref={"min_bytes": 12 * (1 << 25), "flops": 0, "compute_dtype": "fp32"},
        dev=H100_DEV,
        busy_us=135.0,
        launches=1,
        kernels=[],
    )
    assert roof["bottleneck"] == "MEMORY-BOUND"

    heldout_fail = {
        "valid": False,
        "reward": 0.0,
        "gpu_family": "H100",
        "compiled": True,
        "ran_all_cases": True,
        "cases": [
            {
                "kind": "heldout",
                "ok": False,
                "reason": "output 0: 0.01% outside atol=1.6e-4 (size 1531 x 1000)",
                "outputs": [
                    {
                        "index": 0,
                        "shape": [1531, 1000],
                        "ok": False,
                        "hotspot": {
                            "n_bad": 120,
                            "numel": 1531000,
                            "worst_index": [1530, 999],
                            "worst_cand": 0.0,
                            "worst_ref": 2.5,
                            "max_rel_err": 1.0,
                            "cand_nan": 0,
                            "cand_inf": 0,
                            "ref_nonfinite": 0,
                            "dims": [
                                {
                                    "dim": 0,
                                    "size": 1531,
                                    "n_bad_idx": 1,
                                    "lo": 1530,
                                    "hi": 1530,
                                    "contiguous": True,
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }
    fb_held = render_feedback(heldout_fail, feedback_mode="roofline")
    assert approx_tokens(fb_held) <= 400
    assert not any(str(secret) in fb_held for secret in (1531, 1000, 1530, 999))

    timed_res = _timed_result(roofline=roof, kernel_diagnostics=inspected)
    fb_roof = render_feedback(timed_res, feedback_mode="roofline")
    fb_time = render_feedback(timed_res, feedback_mode="timing_only")
    assert "Roofline:" in fb_roof and "Bottleneck:" in fb_roof
    assert "Roofline:" not in fb_time and "Bottleneck:" not in fb_time and "Time (" in fb_time


def test_single_datum_prefix_preserving_multiturn_packing() -> None:
    def _seq(seq_id: str, toks: list[int], lps: list[float]) -> types.SampledSequence:
        return types.SampledSequence(
            stop_reason="stop",
            sequence_id=seq_id,
            tokens_np=np.array(toks, dtype=np.int64),
            logprobs_np=np.array(lps, dtype=np.float32),
        )

    p1 = [1, 2, 3]
    s1 = _seq("turn-1", [10, 11], [-0.2, -0.4])
    p2 = [*p1, 10, 11, 20, 21]
    s2 = _seq("turn-2", [30, 31, 32], [-0.1, -0.3, -0.5])
    p3 = [*p2, 30, 31, 32, 40]
    s3 = _seq("turn-3", [50], [-0.25])

    denom = 163_840
    advs = [0.6, -0.2, 0.0]
    datum, sampled_lps, mask, turn_of = pack_rollout_datum(
        [RolloutTurn(p1, s1), RolloutTurn(p2, s2), RolloutTurn(p3, s3)],
        advs,
        stability="score_centering",
        denominator=denom,
    )

    full_tokens = [*p3, 50]
    assert datum.model_input.length == len(full_tokens) - 1
    targets = list(datum.loss_fn_inputs["target_tokens"].data)
    weights = list(datum.loss_fn_inputs["weights"].data)
    adv_data = list(datum.loss_fn_inputs["advantages"].data)
    assert targets == full_tokens[1:]
    assert sum(mask) == 2 + 3 + 1 == 6
    assert len(sampled_lps) == 6
    assert weights == [1.0 if keep else 0.0 for keep in mask]

    # Prompt and feedback targets receive zero advantage; sampled tokens receive turn_adv / denom.
    for keep, a_val, t_idx in zip(mask, adv_data, turn_of, strict=True):
        if not keep:
            assert a_val == 0.0 and t_idx == -1
        else:
            assert a_val == pytest.approx(advs[t_idx] / denom, rel=1e-5)

    # Score-centering provenance spans cover model_input and target_tokens exactly.
    assert datum.model_input_spans is not None and datum.loss_fn_input_spans is not None
    assert sum(s.length for s in datum.model_input_spans) == datum.model_input.length
    assert sum(s.length for s in datum.loss_fn_input_spans) == len(targets)

    # Prefix violation and duplicate sequence_id must fail loudly.
    with pytest.raises(ValueError, match="strictly extend"):
        pack_rollout_datum(
            [RolloutTurn(p1, s1), RolloutTurn([99, 98, 97, 96, 95, 94], s2)], [0.1, 0.2]
        )
    with pytest.raises(ValueError, match="distinct nonempty sequence_id"):
        pack_rollout_datum(
            [RolloutTurn(p1, s1), RolloutTurn(p2, _seq("turn-1", [30, 31], [-0.1, -0.2]))],
            [0.1, 0.2],
            stability="score_centering",
        )

    # KL diagnostics across turns.
    assert kl_sample_train_v2([-0.2, -0.4], [-0.2, -0.4]) == 0.0
    fake_trained = [
        (lp - 0.1 if keep else 0.0)
        for lp, keep in zip(datum.loss_fn_inputs["logprobs"].data, mask, strict=True)
    ]
    fake_fb = SimpleNamespace(loss_fn_outputs=[{"logprobs": SimpleNamespace(data=fake_trained)}])
    kl = compute_kl_diagnostics(
        [{"sampled": sampled_lps, "mask": mask, "turn_of": turn_of}],
        fake_fb,
    )
    assert kl["kl_sample_train_v2"] == pytest.approx(0.5 * 0.1**2, rel=1e-4)
    assert set(kl["by_turn"].keys()) == {1, 2, 3}

    parsed = parse_response("<think>short plan</think>\n```python\nclass ModelNew: pass\n```")
    assert parsed.thinking_complete
    extracted = extract_code(parsed.content)
    assert extracted is not None and "ModelNew" in extracted


def test_paired_stats_unseen51_and_audited_showcase() -> None:
    scores_a = {f"p{i}": 0.0 for i in range(24)}
    scores_b = {f"p{i}": (1.0 if i < 14 else 0.0) for i in range(24)}
    fams = {f"p{i}": f"fam{i // 3}" for i in range(24)}
    c = paired_contrast(scores_a, scores_b, fams, resamples=1000, permutations=2000, seed=0)
    assert c["diff"] == pytest.approx(14 / 24)
    assert c["p_perm"] < 0.01
    assert c["n_families"] == 8
    assert holm_bonferroni([0.002, 0.03, 0.4]) == pytest.approx([0.006, 0.06, 0.4])

    exposed_pid = next(iter(HISTORICAL_EXPOSED_TEST_PIDS))
    episodes = [
        {
            "pid": exposed_pid,
            "traj": 0,
            "turns": [{"valid": True, "confirmed": True, "reward": 0.9, "min_reward": 0.8}],
        },
        {
            "pid": "test_64/fresh/op",
            "traj": 0,
            "turns": [{"valid": True, "confirmed": True, "reward": 0.7, "min_reward": 0.6}],
        },
        {
            "pid": "test_64/fresh/op",
            "traj": 1,
            "turns": [{"valid": False, "confirmed": False, "reward": 0.0, "min_reward": 0.0}],
        },
    ]
    assert len(per_problem_metrics(episodes, unseen_only=False)["confirmed_ep"]) == 2
    unseen = per_problem_metrics(episodes, unseen_only=True)
    assert list(unseen["confirmed_ep"].keys()) == ["test_64/fresh/op"]
    assert unseen["conservative_reward"]["test_64/fresh/op"] == pytest.approx(0.3)
    assert bundle_parallel_draws(episodes[1:], k=2) == {"test_64/fresh/op": 1.0}

    showcase_dir = PACKAGE_ROOT / "showcase_kernels"
    manifest = json.loads((showcase_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest["kernels"]) == 19
    assert not (showcase_dir / "h100_09_L2__75_Gemm_GroupNorm_Min_BiasAdd_arm1_t4.py").exists()
    for entry in manifest["kernels"]:
        assert (showcase_dir / entry["file"]).is_file()
