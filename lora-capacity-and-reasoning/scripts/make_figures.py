"""Generate standalone Edward Tufte figures for LoRA capacity and reasoning."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

SHARED_DIR = Path(__file__).resolve().parents[2] / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

from tufte_style import (  # noqa: E402
    TUFTE_COLORS,
    add_source_note,
    apply_tufte_style,
    direct_label,
    horizontal_light_grid,
    range_frame,
    save_figure,
    set_tufte_title,
)

FIGSIZE = (11.0, 6.3)
DARK_BLUE = "#1f3b5c"

# Embedded verified summaries matching the archived forgetting and checkpoint exports
FALLBACK_FORGETTING_64K: list[dict[str, Any]] = [
    {
        "seed": 381,
        "rank": 1,
        "peak_lr": 1e-4,
        "tier2_985": 0.2693689,
        "plat_diff": -0.1189655,
    },
    {
        "seed": 381,
        "rank": 1,
        "peak_lr": 2e-4,
        "tier2_985": 0.3687043,
        "plat_diff": -0.0743995,
    },
    {
        "seed": 381,
        "rank": 4,
        "peak_lr": 2e-4,
        "tier2_985": 0.2883181,
        "plat_diff": -0.0582781,
    },
    {
        "seed": 381,
        "rank": 16,
        "peak_lr": 2e-4,
        "tier2_985": 0.2782264,
        "plat_diff": -0.0586326,
    },
    {
        "seed": 381,
        "rank": 32,
        "peak_lr": 2e-4,
        "tier2_985": 0.2632264,
        "plat_diff": -0.0637089,
    },
    {
        "seed": 381,
        "rank": 16,
        "peak_lr": 4e-4,
        "tier2_985": 0.4977520,
        "plat_diff": -0.0310650,
    },
    {
        "seed": 381,
        "rank": 32,
        "peak_lr": 5.6568542e-4,
        "tier2_985": 0.5964436,
        "plat_diff": 0.2633590,
    },
    {
        "seed": 381,
        "rank": 16,
        "peak_lr": 8e-4,
        "tier2_985": 1.2117048,
        "plat_diff": 1.8893539,
    },
    {
        "seed": 719,
        "rank": 1,
        "peak_lr": 1e-4,
        "tier2_985": 0.2566851,
        "plat_diff": -0.0687772,
    },
    {
        "seed": 719,
        "rank": 1,
        "peak_lr": 2e-4,
        "tier2_985": 0.2375805,
        "plat_diff": -0.0509725,
    },
    {
        "seed": 719,
        "rank": 4,
        "peak_lr": 2e-4,
        "tier2_985": 0.2246712,
        "plat_diff": -0.0591600,
    },
    {
        "seed": 719,
        "rank": 16,
        "peak_lr": 2e-4,
        "tier2_985": 0.2424928,
        "plat_diff": -0.0263469,
    },
    {
        "seed": 719,
        "rank": 16,
        "peak_lr": 8e-4,
        "tier2_985": None,
        "plat_diff": 1.5351741,
    },
]

FALLBACK_TIER_LINES: list[dict[str, Any]] = [
    {
        "a": -0.037753,
        "b": 0.830294,
        "r2": 0.971765,
        "rho": -0.047636,
        "tier_x": [0.499547, 0.500131, 0.473487, 0.327652, 0.298613],
        "tier_y": [0.388559, 0.368704, 0.349288, 0.252175, 0.195651],
    },
    {
        "a": -0.009919,
        "b": 0.562564,
        "r2": 0.919194,
        "rho": -0.017948,
        "tier_x": [0.499547, 0.500131, 0.473487, 0.327652, 0.298613],
        "tier_y": [0.293718, 0.269369, 0.233349, 0.171979, 0.163171],
    },
    {
        "a": -0.015392,
        "b": 0.621814,
        "r2": 0.954884,
        "rho": -0.025381,
        "tier_x": [0.499547, 0.500131, 0.473487, 0.327652, 0.298613],
        "tier_y": [0.312647, 0.288318, 0.265624, 0.199188, 0.162739],
    },
    {
        "a": 0.000786,
        "b": 0.570166,
        "r2": 0.937781,
        "rho": 0.001376,
        "tier_x": [0.499547, 0.500131, 0.473487, 0.327652, 0.298613],
        "tier_y": [0.301190, 0.278226, 0.259206, 0.203574, 0.158900],
    },
    {
        "a": 0.013493,
        "b": 0.995740,
        "r2": 0.884747,
        "rho": 0.013369,
        "tier_x": [0.499547, 0.500131, 0.473487, 0.327652, 0.298613],
        "tier_y": [0.515730, 0.497752, 0.486531, 0.392293, 0.265607],
    },
    {
        "a": -0.015864,
        "b": 0.570244,
        "r2": 0.951481,
        "rho": -0.028615,
        "tier_x": [0.499547, 0.500131, 0.473487, 0.327652, 0.298613],
        "tier_y": [0.281887, 0.263226, 0.243949, 0.185504, 0.143298],
    },
    {
        "a": -0.026752,
        "b": 0.545831,
        "r2": 0.954977,
        "rho": -0.051538,
        "tier_x": [0.498183, 0.503407, 0.475753, 0.326397, 0.302344],
        "tier_y": [0.254552, 0.237580, 0.232510, 0.165280, 0.125873],
    },
    {
        "a": 0.009330,
        "b": 0.506564,
        "r2": 0.974535,
        "rho": 0.018085,
        "tier_x": [0.498183, 0.503407, 0.475753, 0.326397, 0.302344],
        "tier_y": [0.274569, 0.256685, 0.244618, 0.175921, 0.161873],
    },
    {
        "a": -0.026668,
        "b": 0.508611,
        "r2": 0.959457,
        "rho": -0.055334,
        "tier_x": [0.498183, 0.503407, 0.475753, 0.326397, 0.302344],
        "tier_y": [0.237834, 0.224671, 0.206694, 0.150474, 0.118203],
    },
    {
        "a": -0.034284,
        "b": 0.566510,
        "r2": 0.973664,
        "rho": -0.064416,
        "tier_x": [0.498183, 0.503407, 0.475753, 0.326397, 0.302344],
        "tier_y": [0.258495, 0.242493, 0.231921, 0.159719, 0.129164],
    },
]

FALLBACK_NORM_HIST_COUNTS = [
    0,
    3,
    1,
    6,
    9,
    17,
    30,
    33,
    48,
    82,
    101,
    106,
    113,
    129,
    137,
    151,
    180,
    161,
    186,
    157,
    125,
    113,
    104,
    75,
    72,
    52,
    55,
    27,
    14,
    13,
    10,
    9,
    3,
    2,
    3,
    2,
]


def load_forgetting_data(
    mech_json: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load 64-Kibit runs, 10 stable tier lines, and summary regressions."""
    if mech_json is not None and mech_json.exists():
        raw = json.loads(mech_json.read_text())
        runs_64k: list[dict[str, Any]] = []
        stable_keys: set[tuple[int, int, int, str]] = set()
        for run in raw["runs"]:
            if run["bits"] != 65536:
                continue
            matched = run.get("matched", {}).get("0.985", {})
            runs_64k.append(
                {
                    "seed": int(run["seed"]),
                    "rank": int(run["rank"]),
                    "peak_lr": float(run["peak_lr"]),
                    "tier2_985": (
                        float(matched["tier2"]) if "tier2" in matched else None
                    ),
                    "plat_diff": float(run["plateau_python_minus_fiction"]),
                }
            )
            if run["peak_lr"] <= 4.1e-4 and "tier2" in matched:
                stable_keys.add(
                    (
                        int(run["bits"]),
                        int(run["seed"]),
                        int(run["rank"]),
                        str(run["regime"]),
                    )
                )
        tier_lines = [
            tl
            for tl in raw["tier_lines"]
            if tuple(tl["key"]) in stable_keys
            and tl["point"] == "u985"
            and tl["metric"] == "physical_layer_weighted_jaccard"
        ]
        meta = {
            "lr_reg": raw["lr_rank_regression"]["tier2"],
            "pooled_rho": raw["pooled_stable"]["u985"]["pooled"]["rho"],
            "pooled_rho_ci": raw["pooled_stable"]["u985"]["bootstrap_ci95"][
                "pooled_rho"
            ],
        }
        return runs_64k, tier_lines, meta

    meta = {
        "lr_reg": {
            "elasticity_lr": 0.7962124,
            "se_lr": 0.1475269,
            "elasticity_rank": -0.1127284,
            "se_rank": 0.0629656,
            "r2": 0.8552905,
        },
        "pooled_rho": 0.0018795,
        "pooled_rho_ci": [-0.0223554, 0.0270578],
    }
    return FALLBACK_FORGETTING_64K, FALLBACK_TIER_LINES, meta


def load_norm_ratios(
    checkpoint_npz: Path | None,
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64],
    NDArray[np.float64],
    dict[str, float],
]:
    """Load raw 2,329 untouched ratios or exact pre-binned fallback histogram."""
    edges = np.linspace(0.970, 1.034, 37)
    if checkpoint_npz is not None and checkpoint_npz.exists():
        with np.load(checkpoint_npz) as data:
            mask = (
                data["w2_A_unchanged"]
                & (data["w1_B_frobenius"] == 0)
                & (data["w3_B_frobenius"] == 0)
            )
            ratios = data["down_norm_ratio"][mask].astype(np.float64)
        counts, _ = np.histogram(ratios, bins=edges)
        outside = int(np.sum((ratios < edges[0]) | (ratios > edges[-1])))
        stats = {
            "n": float(ratios.size),
            "rms": float(np.sqrt(np.mean(ratios**2))),
            "cv": float(np.std(ratios) / np.mean(ratios)),
            "within_1pct": float(np.mean(np.abs(ratios - 1.0) <= 0.01)),
            "outside": float(outside),
        }
        return ratios, counts.astype(np.float64), edges, stats

    stats = {
        "n": 2329.0,
        "rms": 1.0005552,
        "cv": 0.0097636,
        "within_1pct": 0.6835552,
        "outside": 0.0,
    }
    return None, np.asarray(FALLBACK_NORM_HIST_COUNTS, dtype=np.float64), edges, stats


def make_fig1(out_dir: Path) -> Path:
    """Figure 1: 4 post-training methods across ranks and matched 5e-5 GRPO control."""
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=FIGSIZE,
        sharey=True,
        gridspec_kw={"width_ratios": (1.42, 1.0), "wspace": 0.14},
    )

    base_acc = 64.5
    ranks = [1, 4, 16, 32]
    x_pos = [math.log2(r) for r in ranks]

    for ax in (ax_left, ax_right):
        horizontal_light_grid(ax, (0, 20, 40, 60, 80, 100))
        ax.axhline(
            base_acc,
            color=TUFTE_COLORS["muted"],
            linestyle="--",
            linewidth=1.0,
            zorder=1,
        )

    # Left panel: primary GRPO series (ranks 1..16 blue, collapse to rank 32 dashed crimson)
    grpo_vals = [89.9, 84.0, 87.1, 22.1]
    ax_left.plot(
        x_pos[:3],
        grpo_vals[:3],
        color=TUFTE_COLORS["blue"],
        linewidth=2.2,
        marker="o",
        markersize=5.8,
        zorder=4,
    )
    ax_left.plot(
        x_pos[2:],
        grpo_vals[2:],
        color=TUFTE_COLORS["highlight"],
        linewidth=1.7,
        linestyle="--",
        zorder=3,
    )
    ax_left.plot(
        x_pos[3],
        grpo_vals[3],
        marker="o",
        markersize=6.2,
        color=TUFTE_COLORS["highlight"],
        zorder=5,
    )

    # Visually separated update-16 peak marker (detached from the 32-update series)
    u16_x = x_pos[3] + 0.28
    ax_left.plot(
        u16_x,
        91.2,
        marker="D",
        markersize=5.6,
        markerfacecolor=TUFTE_COLORS["bg"],
        markeredgecolor=TUFTE_COLORS["highlight"],
        markeredgewidth=1.4,
        zorder=5,
    )

    # Secondary methods: teal for positive RFT, neutral charcoal/gray for SFT failures
    secondary = [
        (
            "Winner imitation (RFT)",
            [64.1, 71.9, 69.1, 67.9],
            TUFTE_COLORS["teal"],
            "s",
            "-",
            1.9,
        ),
        (
            "Worked-solution SFT",
            [14.9, 12.9, 15.6, 16.2],
            TUFTE_COLORS["default"],
            "D",
            "-",
            1.7,
        ),
        (
            "Answer-only SFT",
            [53.4, 23.0, 3.5, 0.0],
            TUFTE_COLORS["text_secondary"],
            "^",
            "-.",
            1.8,
        ),
    ]
    for _name, vals, color, marker, ls, lw in secondary:
        ax_left.plot(
            x_pos,
            vals,
            color=color,
            linewidth=lw,
            linestyle=ls,
            marker=marker,
            markersize=5.2,
            zorder=3,
        )

    # Direct labels on left panel (zero legend boxes, zero colons/semicolons)
    direct_label(
        ax_left,
        0.0,
        89.9,
        "GRPO rank 1, 89.9% (+25.5 pp)",
        color=TUFTE_COLORS["blue"],
        dx=8,
        dy=7,
        fontsize=10.0,
    )
    direct_label(
        ax_left,
        u16_x,
        91.2,
        "Update 16 peak (rank 32)\n91.2% before collapse",
        color=TUFTE_COLORS["highlight"],
        dx=8,
        dy=-2,
        fontsize=9.2,
        italic=True,
    )
    direct_label(
        ax_left,
        5.0,
        67.9,
        "Winner imitation (RFT)\n64.1% to 71.9%",
        color=TUFTE_COLORS["teal"],
        dx=14,
        dy=9,
        fontsize=9.6,
    )
    ax_left.text(
        0.06,
        base_acc - 3.6,
        "Base GLM-5.4 (64.5%)",
        fontsize=9.4,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        va="top",
        ha="left",
    )
    direct_label(
        ax_left,
        5.0,
        22.1,
        "GRPO rank 32 collapse\n22.1% at 2.83e-4",
        color=TUFTE_COLORS["highlight"],
        dx=14,
        dy=15,
        fontsize=9.4,
    )
    direct_label(
        ax_left,
        5.0,
        16.2,
        "Worked-solution SFT\n12.9% to 16.2%",
        color=TUFTE_COLORS["default"],
        dx=14,
        dy=-9,
        fontsize=9.4,
    )
    direct_label(
        ax_left,
        5.0,
        0.0,
        "Answer-only SFT (53.4% to 0.0%)",
        color=TUFTE_COLORS["text_secondary"],
        dx=14,
        dy=0,
        fontsize=9.3,
    )

    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels(["1\n(5e-5)", "4\n(1e-4)", "16\n(2e-4)", "32\n(2.83e-4)"])
    ax_left.tick_params(axis="x", labelsize=9.6)
    ax_left.set_xlim(-0.35, 8.45)
    ax_left.set_ylim(-4, 103)
    ax_left.set_yticks([0, 20, 40, 60, 80, 100])
    ax_left.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax_left.set_xlabel("LoRA rank (GRPO learning rate below each rank)")
    ax_left.set_ylabel("Single-try accuracy")
    ax_left.set_title(
        "Post-training matrix across ranks (32 updates)", loc="left", pad=10
    )
    range_frame(ax_left, x_bounds=(0.0, 5.0), y_bounds=(0.0, 100.0))

    # Right panel: matched 5e-5 learning-rate control (2 seeds) + separated high-rate reference
    seeds_matched = [
        ("Seed 1", 89.9, 85.7, TUFTE_COLORS["blue"], "o", "-"),
        ("Seed 2", 92.0, 81.7, DARK_BLUE, "s", "--"),
    ]
    for _label, y1, y32, color, marker, ls in seeds_matched:
        ax_right.plot(
            [0.0, 1.0],
            [y1, y32],
            color=color,
            linewidth=2.0,
            linestyle=ls,
            marker=marker,
            markersize=5.8,
            zorder=4,
        )

    direct_label(
        ax_right,
        0.0,
        92.0,
        "92.0% (seed 2)",
        color=DARK_BLUE,
        dx=-8,
        dy=6,
        ha="right",
        fontsize=9.5,
    )
    direct_label(
        ax_right,
        0.0,
        89.9,
        "89.9% (seed 1)",
        color=TUFTE_COLORS["blue"],
        dx=-8,
        dy=-7,
        ha="right",
        fontsize=9.5,
    )
    direct_label(
        ax_right,
        1.0,
        85.7,
        "85.7% (seed 1)",
        color=TUFTE_COLORS["blue"],
        dx=8,
        dy=7,
        fontsize=9.5,
    )
    direct_label(
        ax_right,
        1.0,
        81.7,
        "81.7% (seed 2)",
        color=DARK_BLUE,
        dx=-8,
        dy=-11,
        ha="right",
        fontsize=9.5,
    )

    # Separated unmatched high-rate reference (seed 1) pointing cleanly to seed 1 at 5e-5
    ref_x = 1.65
    ax_right.axvline(
        1.35,
        ymin=0.05,
        ymax=0.63,
        color=TUFTE_COLORS["axis"],
        linestyle=":",
        linewidth=0.8,
        zorder=1,
    )
    ax_right.plot(
        ref_x,
        22.1,
        marker="o",
        markersize=6.2,
        markerfacecolor=TUFTE_COLORS["bg"],
        markeredgecolor=TUFTE_COLORS["highlight"],
        markeredgewidth=1.5,
        zorder=5,
    )
    ax_right.annotate(
        "",
        xy=(1.05, 85.4),
        xytext=(ref_x, 25.5),
        arrowprops={
            "arrowstyle": "->",
            "color": TUFTE_COLORS["muted"],
            "lw": 0.9,
            "ls": ":",
            "connectionstyle": "arc3,rad=0.16",
        },
        zorder=2,
    )
    direct_label(
        ax_right,
        ref_x,
        22.1,
        "Unmatched reference\nrank 32 at 2.83e-4\n22.1% (seed 1)",
        color=TUFTE_COLORS["highlight"],
        dx=-10,
        dy=0,
        ha="right",
        fontsize=9.2,
        italic=True,
    )

    ax_right.text(
        0.38,
        47.5,
        "At matched 5e-5 rate\nBoth rank-32 seeds train stably\nRank 1 leads by +7.2 pp\n(95% CI +5.0 to +9.5)",
        fontsize=9.4,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text"],
        ha="center",
        va="center",
    )

    ax_right.set_xticks([0.0, 1.0])
    ax_right.set_xticklabels(["Rank 1\n(5e-5)", "Rank 32\n(5e-5)"])
    ax_right.set_xlim(-0.85, 2.02)
    ax_right.set_xlabel("GRPO rank at matched 5e-5 learning rate")
    ax_right.set_title("Matched learning-rate control (2 seeds)", loc="left", pad=10)
    ax_right.tick_params(axis="y", left=False, labelleft=False)
    range_frame(ax_right, x_bounds=(0.0, 1.0), show_left=False)

    set_tufte_title(
        fig,
        "Rank 1 GRPO reaches 89.9% and rank 32 stays stable at matched 5e-5 rate",
        "Single-try accuracy on 256 held-out reasoning problems (base 64.5%)",
        x=0.06,
        y_title=0.97,
        y_subtitle=0.91,
    )
    add_source_note(
        fig,
        "Update-32 evaluations on GLM-5.4 across 256 test problems (seed 1 in left panel). Ranks 1 and 32 use 4 draws per problem except\n"
        "Answer-only SFT rank 1 (4 to 6 draws) and rank 32 (2 draws). Ranks 4 and 16 use 1 draw. Right panel uses 4 draws across 2 seeds.",
        x=0.06,
        y=0.008,
    )

    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.18)
    out_path = out_dir / "fig1_reasoning_methods_and_matched_lr.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, str(out_path))
    return out_path


def make_fig2(
    runs_64k: list[dict[str, Any]], meta: dict[str, Any], out_dir: Path
) -> Path:
    """Figure 2: Log-log fiction F/L vs LR across ranks and high-rate Python reversal."""
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=FIGSIZE,
        gridspec_kw={"width_ratios": (1.28, 1.0), "wspace": 0.25},
    )

    fit_rows = [r for r in runs_64k if r["tier2_985"] is not None]
    design = np.array(
        [
            [
                1.0,
                math.log(r["peak_lr"]),
                math.log(r["rank"]),
                float(r["seed"] == 719),
            ]
            for r in fit_rows
        ]
    )
    target = np.array([math.log(r["tier2_985"]) for r in fit_rows])
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)

    # Distinct rank colors and marker shapes so every point separates cleanly in color and grayscale
    rank_style: dict[int, tuple[str, str]] = {
        1: (TUFTE_COLORS["text_secondary"], "o"),
        4: (TUFTE_COLORS["muted"], "D"),
        16: (TUFTE_COLORS["blue"], "s"),
        32: (TUFTE_COLORS["teal"], "^"),
    }

    # Left panel: log-log fiction F/L at 98.5% vs peak LR
    horizontal_light_grid(ax_left, (0.25, 0.35, 0.5, 1.0, 1.2))

    lr_grid = np.geomspace(1e-4, 8e-4, 80)
    seed_avg_shift = 0.5 * beta[3]
    y_fit = np.exp(
        beta[0] + beta[1] * np.log(lr_grid) + beta[2] * math.log(4.0) + seed_avg_shift
    )
    ax_left.plot(
        lr_grid,
        y_fit,
        color=TUFTE_COLORS["text"],
        linestyle="--",
        linewidth=1.3,
        alpha=0.80,
        zorder=2,
    )

    # Connect seed-381 rank-16 and rank-32 trajectories across learning rates
    for rank_traj, col in (
        (16, TUFTE_COLORS["blue"]),
        (32, TUFTE_COLORS["teal"]),
    ):
        pts = sorted(
            [r for r in fit_rows if r["seed"] == 381 and r["rank"] == rank_traj],
            key=lambda r: r["peak_lr"],
        )
        ax_left.plot(
            [p["peak_lr"] for p in pts],
            [p["tier2_985"] for p in pts],
            color=col,
            linewidth=1.6,
            alpha=0.85,
            zorder=3,
        )

    # Disclosed horizontal offsets at 2e-4 for legibility across ranks and seeds
    jitter_2e4_left = {
        (381, 1): 0.90,
        (381, 4): 0.96,
        (381, 16): 1.03,
        (381, 32): 1.10,
        (719, 1): 0.92,
        (719, 4): 1.00,
        (719, 16): 1.08,
    }
    left_x_vals: list[float] = []
    left_y_vals: list[float] = []
    for row in fit_rows:
        lr = row["peak_lr"]
        if abs(lr - 2e-4) < 1e-6:
            lr_plot = lr * jitter_2e4_left.get((row["seed"], row["rank"]), 1.0)
        elif abs(lr - 1e-4) < 1e-6:
            lr_plot = lr * (0.98 if row["seed"] == 381 else 1.03)
        else:
            lr_plot = lr
        left_x_vals.append(lr_plot)
        left_y_vals.append(float(row["tier2_985"]))
        base_col, marker = rank_style[row["rank"]]
        is_8e4 = lr > 7e-4
        col = TUFTE_COLORS["highlight"] if is_8e4 else base_col
        is_s381 = row["seed"] == 381
        ax_left.scatter(
            lr_plot,
            row["tier2_985"],
            s=56 if is_8e4 else 46,
            marker=marker,
            facecolor=col if is_s381 else TUFTE_COLORS["bg"],
            edgecolor=col,
            linewidth=1.5,
            zorder=5 if is_8e4 else 4,
        )

    # Annotations on left panel (proper R^2 and ±, zero colons/semicolons, generous separation)
    lr_reg = meta["lr_reg"]
    ax_left.text(
        0.92e-4,
        1.78,
        f"Log-log fit (12 runs, $R^2$ = {lr_reg['r2']:.2f})\n"
        f"Learning-rate elasticity +{lr_reg['elasticity_lr']:.2f} \u00b1 {lr_reg['se_lr']:.2f} SE\n"
        f"Rank elasticity {lr_reg['elasticity_rank']:.2f} \u00b1 {lr_reg['se_rank']:.2f} SE",
        fontsize=8.8,
        fontfamily="serif",
        color=TUFTE_COLORS["text"],
        va="top",
        ha="left",
    )

    # Direct label on the dashed trend line in open space below the upper-right segment
    ols_x = 7.4e-4
    ols_y = float(
        np.exp(
            beta[0]
            + beta[1] * math.log(ols_x)
            + beta[2] * math.log(4.0)
            + seed_avg_shift
        )
    )
    ax_left.annotate(
        "Trend line\n(log-log fit)",
        xy=(ols_x, ols_y),
        xytext=(8.3e-4, 0.72),
        fontsize=8.6,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text"],
        ha="center",
        va="top",
        arrowprops={
            "arrowstyle": "-",
            "color": TUFTE_COLORS["text_secondary"],
            "lw": 0.75,
        },
    )

    ax_left.annotate(
        "Small drop with rank at 2e-4\n"
        "(seed 381, 0.37 to 0.26\n"
        "seed 719 ranks 1 to 16, 0.22 to 0.24)",
        xy=(2.18e-4, 0.232),
        xytext=(3.25e-4, 0.205),
        fontsize=8.8,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": TUFTE_COLORS["axis"], "lw": 0.8},
    )

    direct_label(
        ax_left,
        1e-4,
        0.269,
        "rank 1",
        color=TUFTE_COLORS["text_secondary"],
        dx=0,
        dy=12,
        ha="center",
        fontsize=9.0,
    )
    direct_label(
        ax_left,
        4e-4,
        0.498,
        "rank 16 (4e-4)",
        color=TUFTE_COLORS["blue"],
        dx=-6,
        dy=13,
        ha="right",
        fontsize=8.9,
    )
    direct_label(
        ax_left,
        5.657e-4,
        0.596,
        "rank 32 (5.66e-4)",
        color=TUFTE_COLORS["teal"],
        dx=6,
        dy=-17,
        ha="left",
        fontsize=8.9,
    )
    ax_left.annotate(
        "rank 16 at 8e-4 (1.21)\nUnstable, seed 719\npeaked at 98.2%",
        xy=(7.80e-4, 1.24),
        xytext=(9.4e-4, 1.82),
        fontsize=8.8,
        fontfamily="serif",
        color=TUFTE_COLORS["highlight"],
        ha="right",
        va="top",
        arrowprops={"arrowstyle": "-", "color": TUFTE_COLORS["highlight"], "lw": 0.8},
    )

    # Compact inline plain-text seed and rank key (zero legend box, zero colons)
    ax_left.text(
        0.92e-4,
        1.04,
        "Seed 381 filled, 719 open\n"
        "Rank 1 circle, rank 4 diamond\n"
        "Rank 16 square, rank 32 triangle",
        fontsize=8.4,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        va="top",
        ha="left",
    )

    min_lx, max_lx = min(left_x_vals), max(left_x_vals)
    min_ly, max_ly = min(left_y_vals), max(left_y_vals)
    ax_left.set_xscale("log")
    ax_left.set_yscale("log")
    ax_left.set_xticks([1e-4, 2e-4, 4e-4, 5.66e-4, 8e-4])
    ax_left.set_xticklabels(["1e-4", "2e-4", "4e-4", "5.66e-4", "8e-4"])
    ax_left.set_yticks([0.23, 0.35, 0.5, 1.0, 1.2])
    ax_left.set_yticklabels(["0.23", "0.35", "0.5", "1.0", "1.2"])
    ax_left.minorticks_off()
    ax_left.set_xlim(0.86e-4, 10.8e-4)
    ax_left.set_ylim(0.145, 1.95)
    ax_left.set_xlabel("Peak Adam learning rate (log scale)")
    ax_left.set_ylabel("Fiction forgetting ratio at 98.5% memorized")
    ax_left.set_title("Fiction forgetting rises with learning rate", loc="left", pad=10)
    range_frame(ax_left, x_bounds=(min_lx, max_lx), y_bounds=(min_ly, max_ly))

    # Right panel: Python minus fiction F/L over last 100 updates
    horizontal_light_grid(ax_right, (0.0, 0.5, 1.0, 1.5))
    ax_right.axhline(
        0.0,
        color=TUFTE_COLORS["text_secondary"],
        linestyle="--",
        linewidth=0.95,
        zorder=1,
    )

    # Wider horizontal separation at 2e-4 so all 7 points separate clearly in grayscale
    jitter_2e4_right = {
        (381, 1): 0.84,
        (719, 1): 0.90,
        (381, 4): 0.96,
        (719, 4): 1.02,
        (381, 16): 1.08,
        (719, 16): 1.14,
        (381, 32): 1.20,
    }
    right_x_vals: list[float] = []
    right_y_vals: list[float] = []
    for row in runs_64k:
        lr = row["peak_lr"]
        if abs(lr - 2e-4) < 1e-6:
            lr_plot = lr * jitter_2e4_right.get((row["seed"], row["rank"]), 1.0)
        elif abs(lr - 1e-4) < 1e-6:
            lr_plot = lr * (0.95 if row["seed"] == 381 else 1.06)
        else:
            lr_plot = lr
        right_x_vals.append(lr_plot)
        right_y_vals.append(float(row["plat_diff"]))
        base_col, marker = rank_style[row["rank"]]
        col = TUFTE_COLORS["highlight"] if lr > 7e-4 else base_col
        is_s381 = row["seed"] == 381
        ax_right.scatter(
            lr_plot,
            row["plat_diff"],
            s=56 if lr > 7e-4 else 44,
            marker=marker,
            facecolor=col if is_s381 else TUFTE_COLORS["bg"],
            edgecolor=col,
            linewidth=1.5,
            zorder=5 if lr > 7e-4 else 4,
        )

    ax_right.text(
        0.95e-4,
        0.06,
        "Python equals fiction (0)",
        fontsize=8.8,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        va="bottom",
        ha="left",
    )

    # Clean horizontal bracket strictly below zero (never crosses the dashed zero line)
    bracket_y = -0.22
    ax_right.plot(
        [0.95e-4, 0.95e-4, 4.08e-4, 4.08e-4],
        [bracket_y + 0.04, bracket_y, bracket_y, bracket_y + 0.04],
        color=TUFTE_COLORS["text_secondary"],
        linewidth=0.85,
        zorder=3,
    )
    ax_right.text(
        1.98e-4,
        bracket_y - 0.06,
        "All 10 runs at or below 4e-4 stay negative\n(seed 381 ranks 1 to 32, seed 719 ranks 1 to 16)",
        fontsize=8.7,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        ha="center",
        va="top",
    )

    direct_label(
        ax_right,
        5.657e-4,
        0.263,
        "rank 32 (+0.26,\nPython SD 0.29)",
        color=TUFTE_COLORS["teal"],
        dx=-8,
        dy=16,
        ha="right",
        fontsize=9.0,
    )
    direct_label(
        ax_right,
        8e-4,
        1.889,
        "rank 16 seed 381\n+1.89 (Python SD 0.45)",
        color=TUFTE_COLORS["highlight"],
        dx=-10,
        dy=-2,
        ha="right",
        fontsize=9.1,
    )
    direct_label(
        ax_right,
        8e-4,
        1.535,
        "rank 16 seed 719\n+1.54 (Python SD 0.34)",
        color=TUFTE_COLORS["highlight"],
        dx=-10,
        dy=-4,
        ha="right",
        fontsize=9.1,
    )

    min_rx, max_rx = min(right_x_vals), max(right_x_vals)
    min_ry, max_ry = min(right_y_vals), max(right_y_vals)
    ax_right.set_xscale("log")
    ax_right.set_xticks([1e-4, 2e-4, 4e-4, 5.66e-4, 8e-4])
    ax_right.set_xticklabels(["1e-4", "2e-4", "4e-4", "5.66e-4", "8e-4"])
    ax_right.minorticks_off()
    ax_right.set_xlim(0.84e-4, 9.5e-4)
    ax_right.set_ylim(-0.56, 2.12)
    ax_right.set_yticks([0.0, 0.5, 1.0, 1.5, 1.89])
    ax_right.set_yticklabels(["0.0", "0.5", "1.0", "1.5", "1.89"])
    ax_right.set_xlabel("Peak Adam learning rate (log scale)")
    ax_right.set_ylabel("Python minus fiction forgetting (last 100 updates)")
    ax_right.set_title("Python exceeds fiction only at high rates", loc="left", pad=10)
    range_frame(ax_right, x_bounds=(min_rx, max_rx), y_bounds=(min_ry, max_ry))

    set_tufte_title(
        fig,
        "Forgetting rises with learning rate, and reversal appears only at high rates",
        "Memorizing a 17,000-token fiction passage (64 kilobits) across ranks 1 to 32 (12 reached 98.5%)",
        x=0.06,
        y_title=0.97,
        y_subtitle=0.91,
    )
    add_source_note(
        fig,
        "GLM-5.4 memorizing a 17,000-token fiction passage (64 kilobits, 700 updates, constant rate after 15-update warmup). Forgetting ratio\n"
        "divides fractional probe loss increase by memorized fraction. Points at 2e-4 are horizontally offset. Rank 1 at 8e-4 was not tested.",
        x=0.06,
        y=0.008,
    )

    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.18)
    out_path = out_dir / "fig2_forgetting_lr_vs_rank.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, str(out_path))
    return out_path


def _fallback_rug_positions(
    hist_counts: NDArray[np.float64],
    hist_edges: NDArray[np.float64],
    n_marks: int = 250,
) -> NDArray[np.float64]:
    """Generate deterministic stratified rug ticks from histogram counts."""
    total = float(np.sum(hist_counts))
    if total <= 0:
        return np.array([], dtype=np.float64)
    rng = np.random.default_rng(0)
    probs = hist_counts / total
    chosen_bins = rng.choice(len(hist_counts), size=n_marks, replace=True, p=probs)
    lefts = hist_edges[chosen_bins]
    rights = hist_edges[chosen_bins + 1]
    return rng.uniform(lefts, rights)


def make_fig3(
    tier_lines: list[dict[str, Any]],
    meta: dict[str, Any],
    ratios: NDArray[np.float64] | None,
    hist_counts: NDArray[np.float64],
    hist_edges: NDArray[np.float64],
    norm_stats: dict[str, float],
    out_dir: Path,
) -> Path:
    """Figure 3: 5-tier overlap scaling vs theoretical floor, and untouched norm test."""
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=FIGSIZE,
        gridspec_kw={"width_ratios": (1.14, 1.0), "wspace": 0.25},
    )

    # Left panel: 5-tier forgetting normalized by fitted full-overlap forgetting (a + b)
    horizontal_light_grid(ax_left, (0.0, 0.2, 0.4, 0.6, 0.8))

    xs_all = np.array([tl["tier_x"] for tl in tier_lines], dtype=np.float64)
    ys_raw = np.array([tl["tier_y"] for tl in tier_lines], dtype=np.float64)
    at_one = np.array([tl["a"] + tl["b"] for tl in tier_lines], dtype=np.float64)
    ys_norm = ys_raw / at_one[:, None]
    r2_med = float(np.median([tl["r2"] for tl in tier_lines]))
    rhos = np.array([tl["rho"] for tl in tier_lines], dtype=np.float64)

    # Theoretical zero-overlap floor band (0.55 to 0.80 of full overlap)
    ax_left.fill_between(
        [0.0, 0.045],
        0.55,
        0.80,
        color=TUFTE_COLORS["red"],
        alpha=0.24,
        linewidth=0.0,
        zorder=1,
    )
    ax_left.plot(
        [0.0, 0.045],
        [0.55, 0.55],
        color=TUFTE_COLORS["red"],
        linewidth=1.0,
        alpha=0.85,
    )
    ax_left.plot(
        [0.0, 0.045],
        [0.80, 0.80],
        color=TUFTE_COLORS["red"],
        linewidth=1.0,
        alpha=0.85,
    )

    # Subtle vertical divider separating extrapolated region from observed tiers
    obs_min_x = float(np.min(xs_all))
    obs_max_x = float(np.max(xs_all))
    ax_left.axvline(
        obs_min_x,
        ymin=0.04,
        ymax=0.88,
        color=TUFTE_COLORS["axis"],
        linestyle=":",
        linewidth=0.8,
        zorder=1,
    )
    ax_left.text(
        obs_min_x - 0.012,
        0.48,
        "Extrapolated",
        fontsize=8.4,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_tertiary"],
        ha="right",
        va="center",
    )
    ax_left.text(
        obs_min_x + 0.012,
        0.48,
        "Observed tiers",
        fontsize=8.4,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_tertiary"],
        ha="left",
        va="center",
    )

    # Individual stable run lines (solid inside observed range, dotted extrapolated to 0)
    x_obs = np.linspace(obs_min_x, obs_max_x, 30)
    x_ext = np.linspace(0.0, obs_min_x, 30)
    for tl in tier_lines:
        scale = tl["a"] + tl["b"]
        a_n = tl["a"] / scale
        b_n = tl["b"] / scale
        ax_left.plot(
            x_obs,
            a_n + b_n * x_obs,
            color=TUFTE_COLORS["muted"],
            linewidth=0.75,
            alpha=0.40,
            zorder=2,
        )
        ax_left.plot(
            x_ext,
            a_n + b_n * x_ext,
            color=TUFTE_COLORS["muted"],
            linewidth=0.7,
            linestyle=":",
            alpha=0.40,
            zorder=2,
        )

    # Exact proportionality reference line y = x stopping cleanly at observed top
    ax_left.plot(
        [0.0, 0.51],
        [0.0, 0.51],
        color=TUFTE_COLORS["text"],
        linewidth=1.3,
        linestyle="--",
        alpha=0.80,
        zorder=3,
    )

    # Scatter all 10 stable runs' 5 tier means (high-contrast gray) and median (steel blue)
    for i in range(5):
        ax_left.scatter(
            xs_all[:, i],
            ys_norm[:, i],
            s=20,
            color=TUFTE_COLORS["default"],
            alpha=0.72,
            edgecolor="none",
            zorder=3,
        )

    med_x = np.median(xs_all, axis=0)
    med_y = np.median(ys_norm, axis=0)
    ax_left.scatter(
        med_x,
        med_y,
        s=58,
        color=TUFTE_COLORS["blue"],
        edgecolor=TUFTE_COLORS["bg"],
        linewidth=0.9,
        zorder=5,
    )

    # Extrapolated intercepts at x = 0 for all 10 stable runs (all inside y >= -0.08 frame)
    ax_left.scatter(
        np.zeros_like(rhos),
        rhos,
        s=28,
        marker="o",
        facecolor=TUFTE_COLORS["bg"],
        edgecolor=TUFTE_COLORS["text"],
        linewidth=1.0,
        zorder=5,
    )

    # Direct tier labels positioned completely clear of the y = x diagonal
    tier_annotations = [
        (0, "Same prefix", 12, 12, "left"),
        (1, "Same domain", 12, -2, "left"),
        (2, "Sister domain", 12, -13, "left"),
        (3, "Python", -10, 12, "right"),
        (4, "arXiv", 8, -11, "left"),
    ]
    for idx, label, dx, dy, ha in tier_annotations:
        direct_label(
            ax_left,
            float(med_x[idx]),
            float(med_y[idx]),
            label,
            color=TUFTE_COLORS["blue"],
            dx=dx,
            dy=dy,
            ha=ha,
            fontsize=9.4,
        )

    ax_left.annotate(
        "Predicted zero-overlap floor\n(0.55 to 0.80 of full overlap)",
        xy=(0.045, 0.675),
        xytext=(0.095, 0.74),
        fontsize=9.0,
        fontfamily="serif",
        color=TUFTE_COLORS["red"],
        va="center",
        ha="left",
        arrowprops={"arrowstyle": "-", "color": TUFTE_COLORS["red"], "lw": 0.85},
    )
    ax_left.annotate(
        f"Extrapolated zero-overlap forgetting\n"
        f"(10 runs -0.06 to +0.02,\n"
        f"pooled {meta['pooled_rho']:.3f})",
        xy=(0.010, float(np.median(rhos))),
        xytext=(0.11, 0.015),
        fontsize=8.9,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text"],
        va="center",
        ha="left",
        arrowprops={
            "arrowstyle": "-",
            "color": TUFTE_COLORS["text_secondary"],
            "lw": 0.75,
        },
    )
    ax_left.text(
        0.65,
        0.60,
        f"Proportionality (y = x)\nMedian 5-tier $R^2$ = {r2_med:.2f}",
        fontsize=9.0,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        ha="right",
        va="bottom",
    )

    ax_left.set_xlim(-0.028, 0.68)
    ax_left.set_ylim(-0.13, 0.88)
    ax_left.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_left.set_yticks([-0.1, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax_left.set_yticklabels(["-0.1", "0.0", "0.2", "0.4", "0.6", "0.8"])
    ax_left.set_xlabel("Expert routing overlap across 75 sparse layers")
    ax_left.set_ylabel("Forgetting relative to fitted full overlap")
    ax_left.set_title(
        "Five-tier forgetting vs. expert overlap (98.5%)", loc="left", pad=10
    )
    range_frame(ax_left, x_bounds=(0.0, obs_max_x), y_bounds=(-0.10, 0.80))

    # Right panel: single-step untouched down-projection norm ratio across 2,329 pairs
    bin_width = float(hist_edges[1] - hist_edges[0])
    density = hist_counts / (norm_stats["n"] * bin_width)
    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

    # Highlight +/- 1% band up to y=47
    ax_right.fill_between(
        [0.99, 1.01],
        0.0,
        47.0,
        color=TUFTE_COLORS["blue"],
        alpha=0.10,
        linewidth=0.0,
        zorder=0,
    )

    # Darkened histogram bars (>= 4.0:1 contrast on #fffff8)
    ax_right.bar(
        centers,
        density,
        width=bin_width * 0.92,
        color=TUFTE_COLORS["default"],
        alpha=0.78,
        edgecolor=TUFTE_COLORS["bg"],
        linewidth=0.45,
        zorder=2,
    )

    # Normal approximation to Kaiming theoretical distribution spanning exact histogram range
    sigma_theory = math.sqrt(1.0 / (5.0 * 2048.0))
    hist_lo, hist_hi = float(hist_edges[0]), float(hist_edges[-1])
    grid = np.linspace(hist_lo, hist_hi, 200)
    gauss = (1.0 / (sigma_theory * math.sqrt(2.0 * math.pi))) * np.exp(
        -0.5 * ((grid - 1.0) / sigma_theory) ** 2
    )
    ax_right.plot(
        grid,
        gauss,
        color=TUFTE_COLORS["text"],
        linestyle="--",
        linewidth=1.4,
        zorder=4,
    )

    # Observed RMS vertical line stopping cleanly at y=47
    rms = norm_stats["rms"]
    ax_right.plot(
        [rms, rms], [0.0, 47.0], color=TUFTE_COLORS["blue"], linewidth=1.7, zorder=5
    )

    # High-contrast rug marks along bottom (from raw NPZ or deterministic bin-stratified fallback)
    if ratios is not None:
        rng = np.random.default_rng(0)
        rug_sample = rng.choice(ratios, size=min(250, ratios.size), replace=False)
    else:
        rug_sample = _fallback_rug_positions(hist_counts, hist_edges, n_marks=250)
    if rug_sample.size > 0:
        ax_right.plot(
            rug_sample,
            np.full_like(rug_sample, -1.4),
            "|",
            color=TUFTE_COLORS["text_secondary"],
            markersize=4.5,
            alpha=0.75,
            clip_on=False,
            zorder=3,
        )

    # Direct annotations in clear open space (zero colons, zero ASCII arrows)
    ax_right.annotate(
        f"Observed RMS {rms:.5f}x\n({int(norm_stats['n']):,} untouched pairs)",
        xy=(rms, 45.5),
        xytext=(1.015, 45.5),
        fontsize=9.3,
        fontfamily="serif",
        color=TUFTE_COLORS["blue"],
        va="center",
        ha="left",
        arrowprops={"arrowstyle": "-", "color": TUFTE_COLORS["blue"], "lw": 0.85},
    )
    ax_right.text(
        1.000,
        49.2,
        f"\u00b11% band covers {100.0 * norm_stats['within_1pct']:.1f}% of pairs "
        f"(CV {100.0 * norm_stats['cv']:.2f}%)",
        fontsize=8.9,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        ha="center",
        va="bottom",
    )
    ax_right.annotate(
        "Random-init prediction\n(Kaiming math,\nmean 1.000,\nCV 0.99%)",
        xy=(0.985, 13.0),
        xytext=(0.954, 37.0),
        fontsize=8.6,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text"],
        va="center",
        ha="left",
        arrowprops={
            "arrowstyle": "-",
            "color": TUFTE_COLORS["text_secondary"],
            "lw": 0.75,
        },
    )
    ax_right.text(
        1.053,
        28.0,
        "Xavier init 2.43x\n(off scale to right)\n\n"
        "Step 1 ranks 1 to 32\nRMS 0.9984x to 1.0011x",
        fontsize=8.7,
        fontfamily="serif",
        fontstyle="italic",
        color=TUFTE_COLORS["text_secondary"],
        ha="right",
        va="center",
    )

    ax_right.set_xlim(0.952, 1.055)
    ax_right.set_ylim(-2.6, 54.5)
    ax_right.set_xticks([0.970, 0.990, 1.000, 1.010, 1.030])
    ax_right.set_xticklabels(["0.97", "0.99", "1.00", "1.01", "1.03"])
    ax_right.set_yticks([0, 10, 20, 30, 40])
    ax_right.set_xlabel("Measured vs predicted untouched expert weight change")
    ax_right.set_ylabel("Density across expert-layer pairs")
    ax_right.set_title(
        "Untouched expert weight change after 1 step (rank 1)", loc="left", pad=10
    )
    range_frame(ax_right, x_bounds=(hist_lo, hist_hi), y_bounds=(0.0, 45.0))

    set_tufte_title(
        fig,
        "Forgetting scales with routing overlap, and untouched weights match theory",
        "Left panel shows 10 stable runs on the 17,000-token passage (rate at most 4e-4). Right panel shows 2,329 pairs after 1 step.",
        x=0.06,
        y_title=0.97,
        y_subtitle=0.91,
    )
    outside_count = int(norm_stats["outside"])
    tail_note = (
        "Zero pairs fall outside the 0.970 to 1.034 histogram bins."
        if outside_count == 0
        else f"{outside_count} pairs fall outside the 0.970 to 1.034 histogram bins."
    )
    add_source_note(
        fig,
        "Left panel pools 28 repeated layers into 75 sparse layers across 640 probes per run. Right panel compares update 1\n"
        f"against update 0 adapter exports on a 256-token passage. {tail_note}",
        x=0.06,
        y=0.008,
    )

    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.18)
    out_path = out_dir / "fig3_router_overlap_and_norm.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, str(out_path))
    return out_path


def main(argv: list[str] | None = None) -> None:
    """Generate all three Tufte PNG figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mech-json",
        type=Path,
        default=None,
        help="Optional path to archived forgetting mechanism JSON; uses embedded verified summaries if omitted.",
    )
    parser.add_argument(
        "--checkpoint-npz",
        type=Path,
        default=None,
        help="Optional path to single-sequence update-1 checkpoint factor NPZ.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "figures",
        help="Directory to write generated PNG files.",
    )
    args = parser.parse_args(argv)
    apply_tufte_style()
    runs_64k, tier_lines, meta = load_forgetting_data(args.mech_json)
    ratios, hist_counts, hist_edges, norm_stats = load_norm_ratios(args.checkpoint_npz)

    paths = [
        make_fig1(args.out_dir),
        make_fig2(runs_64k, meta, args.out_dir),
        make_fig3(
            tier_lines, meta, ratios, hist_counts, hist_edges, norm_stats, args.out_dir
        ),
    ]
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
