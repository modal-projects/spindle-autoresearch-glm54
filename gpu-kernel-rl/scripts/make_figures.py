"""Generate Tufte-style audited figures from raw evaluation JSONL and showcase manifests."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = Path(os.environ.get("TUFTE_STYLE_DIR", str(ROOT.parent / "shared")))
for _p in (str(ROOT), str(SHARED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tufte_style import (  # noqa: E402
    TUFTE_COLORS as COLORS,
)
from tufte_style import (  # noqa: E402
    add_source_note,
    apply_tufte_style,
    direct_label,
    range_frame,
    save_figure,
    set_tufte_title,
)

from tasks import HISTORICAL_EXPOSED_TEST_PIDS  # noqa: E402

EXPECTED_BUILD = "106fae51e237"
BOOTSTRAP_RESAMPLES = 20_000
PERMUTATION_DRAWS = 50_000

# Secondary neutral bar tone with >= 3.7:1 contrast against #fffff8 (WCAG non-text >= 3:1).
GRAY_BAR = "#85857d"


def _build_ok(summary: Mapping[str, Any] | None) -> bool:
    info = summary or {}
    container = info.get("container") or {}
    build = container.get("build")
    if build is not None:
        return str(build) == EXPECTED_BUILD
    return info.get("verifier_backend") != "pooled_v3"


def load_confirmed_run(eval_dir: Path, run_name: str) -> list[dict[str, Any]]:
    """Load an evaluation run and attach strict 3-run confirmation and min-of-3 rewards."""
    run_path = eval_dir / run_name
    episodes = [
        json.loads(line)
        for line in (run_path / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reverify_rows = json.loads((run_path / "reverify.json").read_text(encoding="utf-8"))["rows"]
    by_key: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in reverify_rows:
        by_key[(str(row["pid"]), int(row["traj"]), int(row["turn"]))].append(row)

    for ep in episodes:
        for turn in ep["turns"]:
            key = (str(ep["pid"]), int(ep["traj"]), int(turn["turn"]))
            rows = sorted(by_key.get(key, []), key=lambda r: int(r.get("pass", 0)))[:2]
            orig = (
                bool(turn.get("valid"))
                and bool(turn.get("beats_compile"))
                and not turn.get("infra_failed")
            )
            vids = [(turn.get("summary") or {}).get("verification_id")] + [
                (r.get("summary") or {}).get("verification_id") for r in rows
            ]
            distinct = all(v is not None for v in vids) and len(set(vids)) == len(vids)
            confirmed = (
                orig
                and len(rows) == 2
                and distinct
                and _build_ok(turn.get("summary"))
                and all(_build_ok(r.get("summary")) for r in rows)
                and all(
                    bool(r.get("valid"))
                    and bool(r.get("beats_compile"))
                    and not r.get("infra_failed")
                    for r in rows
                )
            )
            turn["_conf"] = confirmed
            rewards = [float(turn.get("reward") or 0.0)]
            if turn.get("beats_compile"):
                rewards.extend(float(r.get("reward") or 0.0) for r in rows)
                if len(rows) < 2:
                    rewards.append(min(0.5, rewards[0]))
            turn["_rmin"] = min(rewards)
    return episodes


def load_exposed_pids(split_audit_path: Path | None) -> set[str]:
    """Return the 13 historically exposed test_64 problem IDs excluded in unseen_51."""
    if split_audit_path is None:
        return set(HISTORICAL_EXPOSED_TEST_PIDS)
    audit = json.loads(split_audit_path.read_text(encoding="utf-8"))
    return {
        str(pid) for pids in audit["known_prior_noncalibration_exposure"].values() for pid in pids
    }


def per_problem_mean(
    episodes: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[Mapping[str, Any]], float],
    *,
    excluded_pids: set[str] | None = None,
) -> dict[str, float]:
    """Aggregate an episode metric by problem ID."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for ep in episodes:
        pid = str(ep["pid"])
        if excluded_pids and pid in excluded_pids:
            continue
        grouped[pid].append(float(metric_fn(ep)))
    return {pid: statistics.fmean(vals) for pid, vals in grouped.items()}


def bundle_parallel(episodes: Sequence[Mapping[str, Any]], k: int) -> list[dict[str, Any]]:
    """Bundle single-turn parallel draws into equal-generation groups of size k."""
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for ep in episodes:
        grouped[(str(ep["pid"]), int(ep["traj"]) // k)].append(ep)
    return [
        {
            "pid": pid,
            "turns": [turn for member in members for turn in member["turns"]],
        }
        for (pid, _), members in sorted(grouped.items())
        if len(members) == k
    ]


def paired_contrast(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    seed: int = 0,
) -> dict[str, float]:
    """Compute paired mean difference b - a, 95% bootstrap CI, and sign-flip p-value."""
    pids = sorted(set(scores_a) & set(scores_b))
    a_vals = np.array([scores_a[p] for p in pids], dtype=np.float64)
    b_vals = np.array([scores_b[p] for p in pids], dtype=np.float64)
    diffs = b_vals - a_vals
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(PERMUTATION_DRAWS, diffs.size)) * 2 - 1
    p_val = (np.count_nonzero(np.abs(signs @ diffs) >= abs(float(diffs.sum())) - 1e-12) + 1) / (
        PERMUTATION_DRAWS + 1
    )
    boot_idx = rng.integers(0, diffs.size, size=(BOOTSTRAP_RESAMPLES, diffs.size))
    lo, hi = np.quantile(diffs[boot_idx].mean(axis=1), [0.025, 0.975])
    return {
        "mean_a": float(a_vals.mean()),
        "mean_b": float(b_vals.mean()),
        "diff": float(diffs.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "p": float(p_val),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, float(p_values[idx]) * (m - rank)))
        adjusted[idx] = running
    return adjusted


def _ep_valid(ep: Mapping[str, Any]) -> float:
    return float(any(bool(t.get("valid")) for t in ep["turns"]))


def _ep_confirmed(ep: Mapping[str, Any]) -> float:
    return float(any(bool(t.get("_conf")) for t in ep["turns"]))


def _ep_min3_reward(ep: Mapping[str, Any]) -> float:
    return max((float(t.get("_rmin", 0.0)) for t in ep["turns"]), default=0.0)


def _fmt_x(val: float) -> str:
    return f"{val + 1e-6:.2f}x"


def _fmt_p(p: float) -> str:
    if p < 0.0005:
        return "p < 0.001"
    return f"p = {p + 1e-12:.3f}"


def make_fig1_h100_single_vs_multiturn(
    eval_dir: Path,
    exposed_pids: set[str],
    out_path: Path,
) -> None:
    """Figure 1: Single-turn H100 RL gains versus 4-turn H100 null and feedback ablation."""
    p8 = {
        ck: load_confirmed_run(eval_dir, f"eval_{ck}_p8_h100")
        for ck in ("base", "arm1", "arm2", "arm3")
    }
    s4 = {
        "base": load_confirmed_run(eval_dir, "eval_base_s4_h100"),
        "base_timing": load_confirmed_run(eval_dir, "eval_base_s4_timing_h100"),
        "arm1": load_confirmed_run(eval_dir, "eval_arm1_s4_h100"),
        "arm2": load_confirmed_run(eval_dir, "eval_arm2_s4_h100"),
        "arm3a": load_confirmed_run(eval_dir, "eval_arm3_rft_s4_h100"),
        "arm3": load_confirmed_run(eval_dir, "eval_arm3_s4_h100"),
        "arm3_timing": load_confirmed_run(eval_dir, "eval_arm3_s4_timing_h100"),
    }

    p8_pairs = [
        ("base", "arm1"),
        ("base", "arm2"),
        ("base", "arm3"),
        ("arm1", "arm2"),
        ("arm1", "arm3"),
    ]
    p8_stats: dict[tuple[str, str, str], dict[str, float]] = {}
    for metric_name, fn in (("valid", _ep_valid), ("conf", _ep_confirmed)):
        for sub_name, excl in (("all64", None), ("unseen51", exposed_pids)):
            contrasts = [
                paired_contrast(
                    per_problem_mean(p8[a], fn, excluded_pids=excl),
                    per_problem_mean(p8[b], fn, excluded_pids=excl),
                )
                for a, b in p8_pairs
            ]
            holm_ps = holm_bonferroni([c["p"] for c in contrasts])
            for (a, b), c, hp in zip(p8_pairs, contrasts, holm_ps, strict=True):
                if a == "base":
                    p8_stats[(metric_name, b, sub_name)] = {**c, "holm_p": hp}

    s4_stats: dict[tuple[str, str], dict[str, float]] = {}
    for arm in ("arm1", "arm2", "arm3a", "arm3"):
        for sub_name, excl in (("all64", None), ("unseen51", exposed_pids)):
            s4_stats[(arm, sub_name)] = paired_contrast(
                per_problem_mean(s4["base"], _ep_confirmed, excluded_pids=excl),
                per_problem_mean(s4[arm], _ep_confirmed, excluded_pids=excl),
            )

    fb_stats: dict[tuple[str, str], dict[str, float]] = {}
    for ck in ("base", "arm3"):
        for sub_name, excl in (("all64", None), ("unseen51", exposed_pids)):
            fb_stats[(ck, sub_name)] = paired_contrast(
                per_problem_mean(s4[f"{ck}_timing"], _ep_confirmed, excluded_pids=excl),
                per_problem_mean(s4[ck], _ep_confirmed, excluded_pids=excl),
            )

    fig = plt.figure(figsize=(12.2, 6.8))
    ax_l = fig.add_axes((0.180, 0.175, 0.285, 0.625))
    ax_r = fig.add_axes((0.680, 0.175, 0.285, 0.625))

    set_tufte_title(
        fig,
        "Single-turn RL raises H100 kernel quality, while four-turn gains stay null",
        "Paired difference vs baseline in percentage points (95% bootstrap CI) on all 64 tasks (filled) and 51 unseen (open). Blue marks Holm p < 0.05",
        x=0.025,
        y_title=0.968,
        y_subtitle=0.916,
    )
    # Left-align panel titles cleanly with the model-label margin on each side.
    fig.text(
        0.025,
        0.848,
        "Single-turn H100 (8 parallel tries, 512 draws per model)",
        fontsize=11.4,
        fontfamily="serif",
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )
    fig.text(
        0.525,
        0.848,
        "Four-turn H100 (4 sequential turns, 192 episodes per model)",
        fontsize=11.4,
        fontfamily="serif",
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )

    left_rows = [
        ("valid", "arm1", "Single-turn H100 RL", 7.15, True),
        ("valid", "arm2", "4-turn H100 RL", 5.85, False),
        ("valid", "arm3", "SFT + 4-turn H100 RL", 4.65, False),
        ("conf", "arm1", "Single-turn H100 RL", 2.75, True),
        ("conf", "arm2", "4-turn H100 RL", 1.55, True),
        ("conf", "arm3", "SFT + 4-turn H100 RL", 0.35, False),
    ]

    # Segmented dashed zero lines cover only the data rows, never striking through headers.
    ax_l.plot([0.0, 0.0], [4.15, 7.65], color=COLORS["text_tertiary"], ls="--", lw=0.9, zorder=1)
    ax_l.plot([0.0, 0.0], [-0.15, 3.25], color=COLORS["text_tertiary"], ls="--", lw=0.9, zorder=1)
    ax_l.text(
        0.0, 7.75, "Base", fontsize=8.8, color=COLORS["text_secondary"], ha="center", va="bottom"
    )

    l_bounds: list[float] = []
    for metric_name, arm, label, y, holds in left_rows:
        color = COLORS["blue"] if holds else COLORS["default"]
        st64 = p8_stats[(metric_name, arm, "all64")]
        st51 = p8_stats[(metric_name, arm, "unseen51")]
        d64, lo64, hi64 = 100 * st64["diff"], 100 * st64["lo"], 100 * st64["hi"]
        d51, lo51, hi51 = 100 * st51["diff"], 100 * st51["lo"], 100 * st51["hi"]
        l_bounds.extend((lo64, hi64, lo51, hi51))

        ax_l.errorbar(
            d64,
            y + 0.16,
            xerr=[[d64 - lo64], [hi64 - d64]],
            fmt="o",
            color=color,
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=5.4,
            elinewidth=1.4,
            capsize=2.2,
            zorder=4,
        )
        ax_l.errorbar(
            d51,
            y - 0.16,
            xerr=[[d51 - lo51], [hi51 - d51]],
            fmt="o",
            color=color,
            markerfacecolor=COLORS["bg"],
            markeredgecolor=color,
            markeredgewidth=1.3,
            markersize=5.2,
            elinewidth=1.0,
            linestyle="none",
            capsize=1.9,
            alpha=0.92,
            zorder=3,
        )
        ax_l.text(-10.5, y, label, ha="right", va="center", fontsize=9.6, color=COLORS["text"])
        right_edge = max(hi64, hi51)
        tag = f"{d64:+.1f} pp (Holm {_fmt_p(st64['holm_p'])})"
        ax_l.text(
            right_edge + 0.9,
            y + 0.02,
            tag,
            ha="left",
            va="center",
            fontsize=8.9,
            color=color if holds else COLORS["text_secondary"],
        )

    base_v64 = 100 * p8_stats[("valid", "arm1", "all64")]["mean_a"]
    base_v51 = 100 * p8_stats[("valid", "arm1", "unseen51")]["mean_a"]
    base_c64 = 100 * p8_stats[("conf", "arm1", "all64")]["mean_a"]
    base_c51 = 100 * p8_stats[("conf", "arm1", "unseen51")]["mean_a"]
    hdr_bbox = {"facecolor": COLORS["bg"], "edgecolor": "none", "pad": 1.2}
    ax_l.text(
        -32.8,
        8.40,
        f"Valid kernel rate (Base: {base_v64:.1f}% all 64, {base_v51:.1f}% unseen)",
        fontsize=9.6,
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="center",
        bbox=hdr_bbox,
        clip_on=False,
    )
    ax_l.text(
        -32.8,
        3.68,
        f"Confirmed win per draw (Base: {base_c64:.1f}% all 64, {base_c51:.1f}% unseen)",
        fontsize=9.6,
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="center",
        bbox=hdr_bbox,
        clip_on=False,
    )

    top64 = p8_stats[("valid", "arm1", "all64")]
    top51 = p8_stats[("valid", "arm1", "unseen51")]
    ax_l.annotate(
        "All 64 tasks (filled)",
        xy=(100 * top64["diff"], 7.31),
        xytext=(100 * top64["diff"] + 0.8, 7.82),
        fontsize=8.3,
        fontstyle="italic",
        color=COLORS["blue"],
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": COLORS["axis"], "lw": 0.6},
    )
    ax_l.annotate(
        "51 unseen (open)",
        xy=(100 * top51["diff"], 6.99),
        xytext=(100 * top51["diff"] + 1.0, 6.48),
        fontsize=8.3,
        fontstyle="italic",
        color=COLORS["blue"],
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": COLORS["axis"], "lw": 0.6},
    )

    right_rl_rows = [
        ("arm1", "Single-turn H100 RL", 7.25),
        ("arm2", "4-turn H100 RL", 6.15),
        ("arm3a", "Winner-imitation SFT", 5.05),
        ("arm3", "SFT + 4-turn H100 RL", 3.95),
    ]
    ax_r.plot([0.0, 0.0], [3.45, 7.72], color=COLORS["text_tertiary"], ls="--", lw=0.9, zorder=1)
    ax_r.plot([0.0, 0.0], [-0.05, 2.08], color=COLORS["text_tertiary"], ls="--", lw=0.9, zorder=1)
    ax_r.text(
        0.0, 7.80, "Base", fontsize=8.8, color=COLORS["text_secondary"], ha="center", va="bottom"
    )
    ax_r.text(
        0.0,
        2.16,
        "Timing-only",
        fontsize=8.6,
        color=COLORS["teal"],
        ha="center",
        va="bottom",
    )

    r_bounds: list[float] = []
    for arm, label, y in right_rl_rows:
        st64 = s4_stats[(arm, "all64")]
        st51 = s4_stats[(arm, "unseen51")]
        d64, lo64, hi64 = 100 * st64["diff"], 100 * st64["lo"], 100 * st64["hi"]
        d51, lo51, hi51 = 100 * st51["diff"], 100 * st51["lo"], 100 * st51["hi"]
        r_bounds.extend((lo64, hi64, lo51, hi51))
        ax_r.errorbar(
            d64,
            y + 0.15,
            xerr=[[d64 - lo64], [hi64 - d64]],
            fmt="o",
            color=COLORS["default"],
            markerfacecolor=COLORS["default"],
            markersize=5.2,
            elinewidth=1.3,
            capsize=2.1,
            zorder=4,
        )
        ax_r.errorbar(
            d51,
            y - 0.15,
            xerr=[[d51 - lo51], [hi51 - d51]],
            fmt="o",
            color=COLORS["default"],
            markerfacecolor=COLORS["bg"],
            markeredgecolor=COLORS["default"],
            markeredgewidth=1.2,
            markersize=5.0,
            elinewidth=1.0,
            capsize=1.8,
            alpha=0.92,
            zorder=3,
        )
        ax_r.text(-13.8, y, label, ha="right", va="center", fontsize=9.6, color=COLORS["text"])
        right_edge = max(hi64, hi51)
        ax_r.text(
            right_edge + 0.9,
            y + 0.02,
            f"{100 * st64['mean_b']:.1f}% ({d64:+.1f} pp)",
            ha="left",
            va="center",
            fontsize=8.9,
            color=COLORS["text_secondary"],
        )

    right_fb_rows = [
        ("base", "Base model\n(37.0% vs 35.9%)", 1.55),
        ("arm3", "SFT + 4-turn H100 RL\n(32.8% vs 35.4%)", 0.45),
    ]
    for ck, label, y in right_fb_rows:
        st64 = fb_stats[(ck, "all64")]
        st51 = fb_stats[(ck, "unseen51")]
        d64, lo64, hi64 = 100 * st64["diff"], 100 * st64["lo"], 100 * st64["hi"]
        d51, lo51, hi51 = 100 * st51["diff"], 100 * st51["lo"], 100 * st51["hi"]
        r_bounds.extend((lo64, hi64, lo51, hi51))
        ax_r.errorbar(
            d64,
            y + 0.15,
            xerr=[[d64 - lo64], [hi64 - d64]],
            fmt="s",
            color=COLORS["teal"],
            markerfacecolor=COLORS["teal"],
            markersize=4.9,
            elinewidth=1.3,
            capsize=2.1,
            zorder=4,
        )
        ax_r.errorbar(
            d51,
            y - 0.15,
            xerr=[[d51 - lo51], [hi51 - d51]],
            fmt="s",
            color=COLORS["teal"],
            markerfacecolor=COLORS["bg"],
            markeredgecolor=COLORS["teal"],
            markeredgewidth=1.2,
            markersize=4.8,
            elinewidth=1.0,
            capsize=1.8,
            alpha=0.92,
            zorder=3,
        )
        ax_r.text(-13.8, y, label, ha="right", va="center", fontsize=9.6, color=COLORS["text"])
        right_edge = max(hi64, hi51)
        ax_r.text(
            right_edge + 0.9,
            y + 0.02,
            f"{d64:+.1f} pp (raw {_fmt_p(st64['p'])})",
            ha="left",
            va="center",
            fontsize=8.9,
            color=COLORS["teal"],
        )

    base_s4_64 = 100 * s4_stats[("arm1", "all64")]["mean_a"]
    base_s4_51 = 100 * s4_stats[("arm1", "unseen51")]["mean_a"]
    ax_r.text(
        -36.0,
        8.40,
        f"Confirmed success vs Base (Base: {base_s4_64:.1f}% all 64, {base_s4_51:.1f}% unseen)",
        fontsize=9.6,
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="center",
        bbox=hdr_bbox,
        clip_on=False,
    )
    ax_r.text(
        -36.0,
        2.68,
        "Feedback ablation (roofline minus timing-only)",
        fontsize=9.6,
        fontstyle="italic",
        color=COLORS["teal"],
        ha="left",
        va="center",
        bbox=hdr_bbox,
        clip_on=False,
    )
    ax_r.text(
        2.4,
        3.22,
        "All 4-turn RL contrasts are null\n(raw p >= 0.192, Holm p = 1.000)",
        fontsize=8.5,
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="center",
    )

    for ax, bounds, xlim, ticks in (
        (ax_l, l_bounds, (-10.0, 31.0), (-5, 0, 5, 10, 15)),
        (ax_r, r_bounds, (-13.5, 27.5), (-10, -5, 0, 5)),
    ):
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.35, 8.95)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}" if t > 0 else f"{t:d}" for t in ticks])
        ax.set_yticks([])
        ax.set_xlabel("Paired difference (percentage points)", labelpad=7)
        range_frame(ax, (min(bounds), max(bounds)), show_left=False)

    add_source_note(
        fig,
        "Confirmed wins pass Verifier v3.0 and beat eager PyTorch and graph-free torch.compile by >= 5% across 3 H100 runs.\n"
        "Intervals resample tasks (64 total, 51 unseen). Single-turn Holm adjusts 5 contrasts; four-turn Holm adjusts 8.",
        x=0.025,
        y=0.022,
    )
    save_figure(fig, str(out_path))


def make_fig2_serial_vs_parallel(
    eval_dir: Path,
    exposed_pids: set[str],
    out_path: Path,
) -> None:
    """Figure 2: Paired Tufte slopegraph comparing equal-budget parallel vs serial scaling on H100."""
    p8 = {
        ck: load_confirmed_run(eval_dir, f"eval_{ck}_p8_h100")
        for ck in ("base", "arm1", "arm2", "arm3")
    }
    s4 = {
        ck: load_confirmed_run(eval_dir, f"eval_{ck}_s4_h100")
        for ck in ("base", "arm1", "arm2", "arm3")
    }
    s8 = {ck: load_confirmed_run(eval_dir, f"eval_{ck}_s8_h100") for ck in ("base", "arm2", "arm3")}

    k4_data: dict[str, dict[str, float]] = {}
    for ck in ("base", "arm1", "arm2", "arm3"):
        k4_data[ck] = paired_contrast(
            per_problem_mean(bundle_parallel(p8[ck], 4), _ep_confirmed),
            per_problem_mean(s4[ck], _ep_confirmed),
        )
    k8_data: dict[str, dict[str, float]] = {}
    for ck in ("base", "arm2", "arm3"):
        k8_data[ck] = paired_contrast(
            per_problem_mean(bundle_parallel(p8[ck], 8), _ep_confirmed),
            per_problem_mean(s8[ck], _ep_confirmed),
        )

    u_base_k4 = paired_contrast(
        per_problem_mean(bundle_parallel(p8["base"], 4), _ep_confirmed, excluded_pids=exposed_pids),
        per_problem_mean(s4["base"], _ep_confirmed, excluded_pids=exposed_pids),
    )
    u_base_k8 = paired_contrast(
        per_problem_mean(bundle_parallel(p8["base"], 8), _ep_confirmed, excluded_pids=exposed_pids),
        per_problem_mean(s8["base"], _ep_confirmed, excluded_pids=exposed_pids),
    )
    u_arm2_k8 = paired_contrast(
        per_problem_mean(bundle_parallel(p8["arm2"], 8), _ep_confirmed, excluded_pids=exposed_pids),
        per_problem_mean(s8["arm2"], _ep_confirmed, excluded_pids=exposed_pids),
    )

    fig = plt.figure(figsize=(14.0, 7.0))
    ax4 = fig.add_axes((0.035, 0.175, 0.450, 0.640))
    ax8 = fig.add_axes((0.525, 0.175, 0.450, 0.640))

    set_tufte_title(
        fig,
        "Serial refinement beats parallel sampling at equal generation budget",
        "Confirmed episode success (%) on all 64 H100 tasks (Verifier v3.0 three-run confirmation)",
        x=0.030,
        y_title=0.968,
        y_subtitle=0.914,
    )
    ax4.set_title("4 generations per task", loc="left", pad=10, fontsize=11.8)
    ax8.set_title("8 generations per task", loc="left", pad=10, fontsize=11.8)

    # Distinct color, line style, and marker shape for every model (legible in grayscale).
    styles: dict[str, tuple[str, str, float, str, str]] = {
        "base": ("Base", COLORS["blue"], 2.3, "-", "o"),
        "arm2": ("4-turn H100 RL", COLORS["teal"], 2.0, "-", "s"),
        "arm1": ("Single-turn H100 RL", COLORS["default"], 1.4, "--", "^"),
        "arm3": ("SFT + 4-turn H100 RL", COLORS["text_secondary"], 1.4, ":", "D"),
    }

    k4_left_vals: list[float] = []
    k4_right_vals: list[float] = []
    k4_left_dy = {"arm3": 12.0, "arm1": 1.5, "arm2": -10.5, "base": 0.0}
    k4_right_dy = {"base": 3.5, "arm1": 6.5, "arm2": -2.5, "arm3": -10.5}
    for ck in ("arm3", "arm1", "arm2", "base"):
        name, color, lw, ls, marker = styles[ck]
        st = k4_data[ck]
        y0, y1 = 100 * st["mean_a"], 100 * st["mean_b"]
        k4_left_vals.append(y0)
        k4_right_vals.append(y1)
        sig = ck == "base"
        line_lw = lw if sig else (1.5 if ck == "arm2" else lw)
        mfc = COLORS["bg"] if ck == "arm1" else color
        ax4.plot(
            [0, 1],
            [y0, y1],
            color=color,
            linewidth=line_lw,
            linestyle=ls,
            marker=marker,
            markerfacecolor=mfc,
            markeredgecolor=color,
            markeredgewidth=1.2,
            markersize=5.8 if sig else 5.0,
            zorder=4 if sig else (3 if ck == "arm2" else 2),
        )
        left_label = f"{name}  {y0:.1f}%"
        direct_label(
            ax4,
            0,
            y0,
            left_label,
            color=color if ck in ("base", "arm2") else COLORS["text_secondary"],
            dx=-8,
            dy=k4_left_dy[ck],
            ha="right",
            fontsize=8.9,
        )
        delta_txt = f"{name}  {y1:.1f}% ({100 * st['diff']:+.1f} pp, {_fmt_p(st['p'])})"
        direct_label(
            ax4,
            1,
            y1,
            delta_txt,
            color=color if ck in ("base", "arm2") else COLORS["text_secondary"],
            dx=8,
            dy=k4_right_dy[ck],
            ha="left",
            fontsize=8.8 if sig else 8.4,
        )

    direct_label(
        ax4,
        0,
        30.5,
        "(same 30.5% start)",
        color=COLORS["text_tertiary"],
        dx=-8,
        dy=-22.0,
        ha="right",
        fontsize=7.9,
        italic=True,
    )

    k8_left_vals: list[float] = []
    k8_right_vals: list[float] = []
    k8_left_dy = {"arm3": 2.0, "arm2": 1.5, "base": -5.0}
    k8_right_dy = {"base": 1.5, "arm2": 1.0, "arm3": -2.5}
    for ck in ("arm3", "arm2", "base"):
        name, color, lw, ls, marker = styles[ck]
        st = k8_data[ck]
        y0, y1 = 100 * st["mean_a"], 100 * st["mean_b"]
        k8_left_vals.append(y0)
        k8_right_vals.append(y1)
        sig = ck in ("base", "arm2")
        ax8.plot(
            [0, 1],
            [y0, y1],
            color=color,
            linewidth=lw if sig else 1.4,
            linestyle=ls,
            marker=marker,
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=5.8 if sig else 5.0,
            zorder=4 if sig else 2,
        )
        direct_label(
            ax8,
            0,
            y0,
            f"{name}  {y0:.1f}%",
            color=color if sig else COLORS["text_secondary"],
            dx=-8,
            dy=k8_left_dy[ck],
            ha="right",
            fontsize=8.9,
        )
        delta_txt = f"{name}  {y1:.1f}% ({100 * st['diff']:+.1f} pp, {_fmt_p(st['p'])})"
        direct_label(
            ax8,
            1,
            y1,
            delta_txt,
            color=color if sig else COLORS["text_secondary"],
            dx=8,
            dy=k8_right_dy[ck],
            ha="left",
            fontsize=8.8 if sig else 8.4,
        )

    ax4.vlines(
        0, min(k4_left_vals), max(k4_left_vals), color=COLORS["axis"], linewidth=0.9, zorder=0
    )
    ax4.vlines(
        1, min(k4_right_vals), max(k4_right_vals), color=COLORS["axis"], linewidth=0.9, zorder=0
    )
    ax8.vlines(
        0, min(k8_left_vals), max(k8_left_vals), color=COLORS["axis"], linewidth=0.9, zorder=0
    )
    ax8.vlines(
        1, min(k8_right_vals), max(k8_right_vals), color=COLORS["axis"], linewidth=0.9, zorder=0
    )

    for ax, labels in (
        (ax4, ("4 parallel", "4 serial")),
        (ax8, ("8 parallel", "8 serial")),
    ):
        ax.set_xlim(-1.55, 3.30)
        ax.set_ylim(21.5, 52.0)
        ax.set_xticks((0, 1))
        ax.set_xticklabels(labels, fontsize=10.2)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(bottom=False, left=False)

    ax4.annotate(
        "Wall-clock trade-off (Base, 4 generations):\n"
        "2.7x longer wall time (2,245 s vs 820 s)\n"
        "and more prompt tokens, with fewer\n"
        "completion tokens (7.1K vs 8.4K).",
        xy=(1.0, 100 * k4_data["base"]["mean_b"]),
        xytext=(-1.25, 48.2),
        fontsize=8.8,
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="top",
        arrowprops={
            "arrowstyle": "-",
            "color": COLORS["axis"],
            "lw": 0.7,
            "connectionstyle": "arc3,rad=-0.12",
        },
    )

    ax8.text(
        -1.35,
        24.2,
        "Single-turn H100 RL was not evaluated at 8 serial turns.",
        fontsize=8.6,
        fontstyle="italic",
        color=COLORS["text_tertiary"],
        ha="left",
        va="center",
    )

    add_source_note(
        fig,
        f"Two-sided paired sign-flip p-values on all 64 tasks (95% CIs in table below). Parallel 4-try and 8-try budgets bundle disjoint\n"
        f"draws from the 8-try run. The 51 unseen tasks keep the same ordering: Base {100 * u_base_k4['diff']:+.1f} pp (4 gens), "
        f"{100 * u_base_k8['diff']:+.1f} pp (8 gens); 4-turn H100 RL {100 * u_arm2_k8['diff']:+.1f} pp (8 gens).",
        x=0.030,
        y=0.025,
    )
    save_figure(fig, str(out_path))


def make_fig3_b200_and_showcase(
    eval_dir: Path,
    exposed_pids: set[str],
    manifest_path: Path,
    out_path: Path,
) -> None:
    """Figure 3: Paired B200 contrasts (95% CI) + 11 selected audited showcase kernels."""
    b200 = {
        ck: load_confirmed_run(eval_dir, f"eval_{ck}_s4_b200") for ck in ("base", "arm3", "arm4")
    }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    b200_pairs = [("base", "arm3"), ("base", "arm4"), ("arm3", "arm4")]
    b200_stats: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for metric_name, fn in (("succ", _ep_confirmed), ("rmin", _ep_min3_reward)):
        for sub_name, excl in (("all64", None), ("unseen51", exposed_pids)):
            contrasts = [
                paired_contrast(
                    per_problem_mean(b200[a], fn, excluded_pids=excl),
                    per_problem_mean(b200[b], fn, excluded_pids=excl),
                )
                for a, b in b200_pairs
            ]
            holm_ps = holm_bonferroni([c["p"] for c in contrasts])
            for (a, b), c, hp in zip(b200_pairs, contrasts, holm_ps, strict=True):
                b200_stats[(metric_name, a, b, sub_name)] = {**c, "holm_p": hp}

    selected_files = [
        (
            "h100_05_test_64__reset_state_scan__selective_output_arm3_rft_t4.py",
            "reset_state_scan/selective (H100, Winner-imitation SFT)",
        ),
        (
            "h100_04_L2__96_ConvTranspose3d_Multiply_Max_GlobalAvgPool_Clamp_arm2_t4.py",
            "L2/96 ConvTranspose3d* (H100, 4-turn H100 RL)",
        ),
        (
            "b200_06_test_64__reset_state_scan__initial_state_arm4_t2.py",
            "reset_state_scan/initial (B200, SFT + 4-turn B200 RL)",
        ),
        (
            "b200_04_test_64__reset_state_scan__boundary_checkpoints_arm4_t4.py",
            "reset_state_scan/boundary (B200, SFT + 4-turn B200 RL)",
        ),
        (
            "h100_02_test_64__stateful_delta_across_chunks__last_query_arm2_t4.py",
            "stateful_delta/last_query (H100, 4-turn H100 RL)",
        ),
        (
            "h100_01_test_64__stateful_delta_across_chunks__final_state_base_t4.py",
            "stateful_delta/final_state (H100, Base)",
        ),
        (
            "h100_06_L2__88_Gemm_GroupNorm_Swish_Multiply_Swish_arm2_t4.py",
            "L2/88 Gemm+GroupNorm (H100, 4-turn H100 RL)",
        ),
        (
            "b200_01_test_64__stateful_delta_across_chunks__last_query_arm3_t4.py",
            "stateful_delta/last_query (B200, SFT + 4-turn H100 RL)",
        ),
        (
            "b200_09_test_64__rotary_cache_write__interleaved_update_base_t3.py",
            "rotary_cache/interleaved* (B200, Base)",
        ),
        (
            "b200_07_test_64__prefix_attention_merge__segment_mix_arm3_t3.py",
            "prefix_attn/segment_mix* (B200, SFT + 4-turn H100 RL)",
        ),
        (
            "b200_10_L3__48_Mamba2ReturnY_arm4_t2.py",
            "L3/48 Mamba2ReturnY (B200, SFT + 4-turn B200 RL)",
        ),
    ]
    by_file = {entry["file"]: entry for entry in manifest["kernels"]}
    if "h100_09_L2__75_Gemm_GroupNorm_Min_BiasAdd_arm1_t4.py" in by_file:
        raise AssertionError(
            "Buggy GroupNorm kernel (L2/75) must be excluded from audited manifest"
        )
    rows = [
        (
            label,
            float(by_file[fname]["speedup_vs_compile_cudagraphs"]),
            float(by_file[fname]["speedup_vs_compile_no_cudagraphs"]),
            "L2__88" in fname,
            "Mamba2" in fname,
        )
        for fname, label in selected_files
    ]
    # Sort by the conservative minimum of the two compile baselines so neither distortion inflates order.
    rows.sort(key=lambda r: min(r[1], r[2]), reverse=True)

    fig = plt.figure(figsize=(13.8, 7.4))
    ax_s = fig.add_axes((0.155, 0.565, 0.255, 0.220))
    ax_r = fig.add_axes((0.155, 0.160, 0.255, 0.220))
    ax_k = fig.add_axes((0.680, 0.160, 0.298, 0.640))

    set_tufte_title(
        fig,
        "B200 RL shows no win edge over H100 RL, and CUDA graphs shrink launch-bound gains",
        "Left: paired B200 contrasts (95% bootstrap CI) on all 64 tasks (filled) and 51 unseen (open). Right: 11 selected audited kernels",
        x=0.025,
        y_title=0.970,
        y_subtitle=0.916,
    )

    # Top-left: B200 confirmed episode success paired contrasts
    fig.text(
        0.025,
        0.842,
        "B200 confirmed episode success (paired delta, pp)",
        fontsize=10.8,
        fontfamily="serif",
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )
    base_s64 = 100 * b200_stats[("succ", "base", "arm4", "all64")]["mean_a"]
    arm3_s64 = 100 * b200_stats[("succ", "arm3", "arm4", "all64")]["mean_a"]
    arm4_s64 = 100 * b200_stats[("succ", "arm3", "arm4", "all64")]["mean_b"]
    fig.text(
        0.025,
        0.798,
        f"All 64 tasks: Base {base_s64:.1f}%, SFT + 4-turn H100 RL {arm3_s64:.1f}%,\n"
        f"SFT + 4-turn B200 RL {arm4_s64:.1f}%",
        fontsize=8.3,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="bottom",
    )

    succ_rows = [
        ("arm3", "arm4", "SFT + 4-turn B200 RL\nvs SFT + 4-turn H100 RL", 2.0, False),
        ("base", "arm4", "SFT + 4-turn B200 RL\nvs Base", 1.0, False),
        ("base", "arm3", "SFT + 4-turn H100 RL\nvs Base", 0.0, False),
    ]
    ax_s.plot([0.0, 0.0], [-0.4, 2.45], color=COLORS["text_tertiary"], ls="--", lw=0.9, zorder=1)
    s_bounds: list[float] = []
    for a, b, label, y, holds in succ_rows:
        col = COLORS["blue"] if holds else COLORS["default"]
        st64 = b200_stats[("succ", a, b, "all64")]
        st51 = b200_stats[("succ", a, b, "unseen51")]
        d64, lo64, hi64 = 100 * st64["diff"], 100 * st64["lo"], 100 * st64["hi"]
        d51, lo51, hi51 = 100 * st51["diff"], 100 * st51["lo"], 100 * st51["hi"]
        s_bounds.extend((lo64, hi64, lo51, hi51))
        ax_s.errorbar(
            d64,
            y + 0.14,
            xerr=[[d64 - lo64], [hi64 - d64]],
            fmt="o",
            color=col,
            markerfacecolor=col,
            markersize=5.0,
            elinewidth=1.35,
            capsize=2.0,
            zorder=4,
        )
        ax_s.errorbar(
            d51,
            y - 0.14,
            xerr=[[d51 - lo51], [hi51 - d51]],
            fmt="o",
            color=col,
            markerfacecolor=COLORS["bg"],
            markeredgecolor=col,
            markeredgewidth=1.25,
            markersize=4.8,
            elinewidth=1.0,
            capsize=1.8,
            alpha=0.92,
            zorder=3,
        )
        ax_s.text(-9.8, y, label, ha="right", va="center", fontsize=8.2, color=COLORS["text"])
        right_edge = max(hi64, hi51)
        ax_s.text(
            right_edge + 0.7,
            y + 0.02,
            f"{d64:+.1f} pp (Holm {_fmt_p(st64['holm_p'])})",
            ha="left",
            va="center",
            fontsize=8.1,
            color=COLORS["text_secondary"],
        )

    st_top64 = b200_stats[("succ", "arm3", "arm4", "all64")]
    st_top51 = b200_stats[("succ", "arm3", "arm4", "unseen51")]
    ax_s.annotate(
        "All 64 tasks",
        xy=(100 * st_top64["diff"], 2.14),
        xytext=(-9.2, 2.55),
        fontsize=7.8,
        fontstyle="italic",
        color=COLORS["text_tertiary"],
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": COLORS["axis"], "lw": 0.6},
    )
    ax_s.annotate(
        "51 unseen",
        xy=(100 * st_top51["diff"], 1.86),
        xytext=(-9.2, 1.48),
        fontsize=7.8,
        fontstyle="italic",
        color=COLORS["text_tertiary"],
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": COLORS["axis"], "lw": 0.6},
    )
    ax_s.set_xlim(-9.5, 25.0)
    ax_s.set_ylim(-0.55, 2.75)
    ax_s.set_xticks((-5, 0, 5, 10))
    ax_s.set_xticklabels(["-5", "0", "+5", "+10"], fontsize=9.2)
    ax_s.set_yticks([])
    ax_s.set_xlabel("Paired difference (pp)", labelpad=3, fontsize=9.2)
    range_frame(ax_s, (min(s_bounds), max(s_bounds)), show_left=False)

    # Bottom-left: B200 conservative min-of-3 reward paired contrasts
    fig.text(
        0.025,
        0.438,
        "B200 min-of-three reward (paired delta)",
        fontsize=10.8,
        fontfamily="serif",
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )
    base_r64 = b200_stats[("rmin", "base", "arm4", "all64")]["mean_a"]
    arm3_r64 = b200_stats[("rmin", "arm3", "arm4", "all64")]["mean_a"]
    arm4_r64 = b200_stats[("rmin", "arm3", "arm4", "all64")]["mean_b"]
    fig.text(
        0.025,
        0.394,
        f"All 64 tasks: Base {base_r64:.3f}, SFT + 4-turn H100 RL {arm3_r64:.3f},\n"
        f"SFT + 4-turn B200 RL {arm4_r64:.3f}",
        fontsize=8.3,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="bottom",
    )

    rmin_rows = [
        ("base", "arm4", "SFT + 4-turn B200 RL\nvs Base", 2.0, True),
        ("base", "arm3", "SFT + 4-turn H100 RL\nvs Base", 1.0, False),
        ("arm3", "arm4", "SFT + 4-turn B200 RL\nvs SFT + 4-turn H100 RL", 0.0, False),
    ]
    ax_r.plot([0.0, 0.0], [-0.4, 2.45], color=COLORS["text_tertiary"], ls="--", lw=0.9, zorder=1)
    r_bounds: list[float] = []
    for a, b, label, y, holds in rmin_rows:
        col = COLORS["blue"] if holds else COLORS["default"]
        st64 = b200_stats[("rmin", a, b, "all64")]
        st51 = b200_stats[("rmin", a, b, "unseen51")]
        d64, lo64, hi64 = st64["diff"], st64["lo"], st64["hi"]
        d51, lo51, hi51 = st51["diff"], st51["lo"], st51["hi"]
        r_bounds.extend((lo64, hi64, lo51, hi51))
        ax_r.errorbar(
            d64,
            y + 0.14,
            xerr=[[d64 - lo64], [hi64 - d64]],
            fmt="o",
            color=col,
            markerfacecolor=col,
            markersize=5.0,
            elinewidth=1.35,
            capsize=2.0,
            zorder=4,
        )
        ax_r.errorbar(
            d51,
            y - 0.14,
            xerr=[[d51 - lo51], [hi51 - d51]],
            fmt="o",
            color=col,
            markerfacecolor=COLORS["bg"],
            markeredgecolor=col,
            markeredgewidth=1.25,
            markersize=4.8,
            elinewidth=1.0,
            capsize=1.8,
            alpha=0.92,
            zorder=3,
        )
        ax_r.text(-0.021, y, label, ha="right", va="center", fontsize=8.2, color=COLORS["text"])
        right_edge = max(hi64, hi51)
        ax_r.text(
            right_edge + 0.004,
            y + 0.02,
            f"{d64:+.3f} (Holm {_fmt_p(st64['holm_p'])})",
            ha="left",
            va="center",
            fontsize=8.1,
            color=col if holds else COLORS["text_secondary"],
        )

    ax_r.set_xlim(-0.020, 0.138)
    ax_r.set_ylim(-0.55, 2.65)
    ax_r.set_xticks((0.00, 0.03, 0.06))
    ax_r.set_xticklabels(["0.00", "+0.03", "+0.06"], fontsize=9.2)
    ax_r.set_yticks([])
    ax_r.set_xlabel("Paired reward difference (min of 3 runs)", labelpad=3, fontsize=9.2)
    range_frame(ax_r, (min(r_bounds), max(r_bounds)), show_left=False)

    # Right panel: 11 selected audited kernels sorted by minimum of the two compile speedups
    fig.text(
        0.445,
        0.842,
        "11 selected audited kernels (out of 19; sorted by min speedup)",
        fontsize=10.8,
        fontfamily="serif",
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )

    n_rows = len(rows)
    y_pos = np.arange(n_rows)[::-1]
    for idx, (y, (label, sp_cg, sp_nocg, is_emul, is_mamba)) in enumerate(
        zip(y_pos, rows, strict=True)
    ):
        bar_color = COLORS["red"] if is_emul else COLORS["blue"]
        ax_k.barh(y + 0.17, sp_cg, height=0.29, color=bar_color, edgecolor="none", zorder=3)
        ax_k.barh(y - 0.16, sp_nocg, height=0.26, color=GRAY_BAR, edgecolor="none", zorder=2)

        ax_k.text(
            -0.14,
            y,
            label,
            ha="right",
            va="center",
            fontsize=8.2,
            color=COLORS["red"] if is_emul else COLORS["text"],
        )

        ax_k.text(
            sp_cg + 0.10,
            y + 0.18,
            _fmt_x(sp_cg),
            ha="left",
            va="center",
            fontsize=8.2,
            color=bar_color,
        )
        ax_k.text(
            sp_nocg + 0.10,
            y - 0.17,
            _fmt_x(sp_nocg),
            ha="left",
            va="center",
            fontsize=8.0,
            color=COLORS["text_secondary"],
        )

        if idx == 0:
            ax_k.annotate(
                "vs CUDA-graph compile",
                xy=(2.20, y + 0.32),
                xytext=(4.35, y + 0.25),
                fontsize=8.2,
                fontstyle="italic",
                color=COLORS["blue"],
                ha="left",
                va="center",
                arrowprops={
                    "arrowstyle": "-",
                    "color": COLORS["axis"],
                    "lw": 0.6,
                    "connectionstyle": "arc3,rad=0.18",
                },
            )
        if idx == 2:
            # Point cleanly into the open space above the long 6.91x graph-free bar.
            ax_k.annotate(
                "vs graph-free compile",
                xy=(5.40, y - 0.03),
                xytext=(4.30, y + 0.85),
                fontsize=8.2,
                fontstyle="italic",
                color=COLORS["text_secondary"],
                ha="left",
                va="center",
                arrowprops={"arrowstyle": "-", "color": COLORS["axis"], "lw": 0.6},
            )
        if is_emul:
            ax_k.text(
                max(sp_cg, sp_nocg) + 1.10,
                y,
                "3-pass bf16 float32 emulation\n(1.7e-5 err on SFT + 4-turn B200 RL)",
                fontsize=7.7,
                fontstyle="italic",
                color=COLORS["red"],
                ha="left",
                va="center",
            )
        if is_mamba:
            ax_k.text(
                max(sp_cg, sp_nocg) + 1.05,
                y,
                f"Launch-bound: {_fmt_x(sp_nocg)} shrinks to {_fmt_x(sp_cg)}",
                fontsize=7.9,
                fontstyle="italic",
                color=COLORS["text_secondary"],
                ha="left",
                va="center",
            )

    max_bar = max(max(r[1], r[2]) for r in rows)
    ax_k.plot(
        [1.0, 1.0], [-0.45, n_rows - 0.45], color=COLORS["text_tertiary"], ls=":", lw=0.9, zorder=1
    )
    ax_k.set_xlim(0.0, 8.65)
    ax_k.set_ylim(-0.62, n_rows - 0.15)
    ax_k.set_xticks((1, 3, 5, 7))
    ax_k.set_xticklabels(["1x", "3x", "5x", "7x"])
    ax_k.set_yticks([])
    ax_k.set_xlabel("Speedup vs torch.compile", labelpad=5, fontsize=9.8)
    range_frame(ax_k, (0.0, max_bar), show_left=False)

    add_source_note(
        fig,
        "Left: paired HBM3e bandwidth rises +1.2 pp for SFT + 4-turn B200 RL vs Base (8.2% to 9.4%, n = 51, p < 0.001). Right: sorted by min speedup;\n"
        "excludes buggy GroupNorm kernel (L2/75). *Caveats: L2/96 weight cache, segment_mix N >= 16 power-of-two mask, rotary_cache full permutation.",
        x=0.025,
        y=0.022,
    )
    save_figure(fig, str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-dir",
        type=Path,
        required=True,
        help="Directory containing raw synced evaluation subdirectories.",
    )
    parser.add_argument(
        "--split-audit",
        type=Path,
        default=None,
        help="Optional split_audit.json path (defaults to HISTORICAL_EXPOSED_TEST_PIDS in tasks.py).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "showcase_kernels/MANIFEST.json",
        help="Path to audited showcase kernel MANIFEST.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "figures",
        help="Output directory for generated PNG figures.",
    )
    args = parser.parse_args()
    apply_tufte_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    exposed = load_exposed_pids(args.split_audit)

    make_fig1_h100_single_vs_multiturn(
        args.eval_dir, exposed, args.out_dir / "fig1_h100_single_vs_multiturn.png"
    )
    make_fig2_serial_vs_parallel(
        args.eval_dir, exposed, args.out_dir / "fig2_serial_vs_parallel_scaling.png"
    )
    make_fig3_b200_and_showcase(
        args.eval_dir,
        exposed,
        args.manifest,
        args.out_dir / "fig3_b200_and_showcase_kernels.png",
    )


if __name__ == "__main__":
    main()
