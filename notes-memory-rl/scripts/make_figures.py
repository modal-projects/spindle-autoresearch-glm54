"""Generate three Tufte-style figures from blind evaluation episode files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "shared"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.environ.get("TUFTE_STYLE_DIR", str(SHARED)))

from tufte_style import (  # noqa: E402
    TUFTE_COLORS as COLORS,
)
from tufte_style import (  # noqa: E402
    add_source_note,
    apply_tufte_style,
    direct_label,
    horizontal_light_grid,
    range_frame,
    save_figure,
    set_tufte_title,
)

from eval import holm, paired_bootstrap_ci  # noqa: E402

type Row = dict[str, Any]
type Runs = dict[str, dict[str, list[Row]]]
type Interval = tuple[float, float, float]

BCP = ("raw", "clean", "faulty", "faulty-silent")
DRIFT = ("drift-s1", "drift-s2", "drift-s3")
FRAMES = ("raw", "clean", "faulty")
BRIGHT = ("raw", "clean", "uncovered")
ARMS = ("base", "armB", "armC")
ALL_MODELS = ("armB", "armC", "base", "base-verify")
TRUST_MODELS = ("base", "base-verify", "armB", "armC")
BOOT_SEED = 1

LABELS = {
    "base": "Base GLM-5.4",
    "base-verify": "Base + verify prompt",
    "armB": "Clean-notes RL",
    "armC": "Mixed-notes RL",
}
BCP_LABELS = {
    "raw": "Raw files only",
    "clean": "Clean notes",
    "faulty": "Faulty (date clues)",
    "faulty-silent": "Faulty (no date clues)",
}
OOD_LABELS = {
    "raw": "Raw files only",
    "clean": "Clean notes",
    "faulty": "Faulty (date clues)",
    "uncovered": "Uncovered notes",
}
MARKS = {"base": "o", "base-verify": "s", "armB": "D", "armC": "^"}
INK = {
    "base": COLORS["default"],
    "base-verify": COLORS["default"],
    "armB": COLORS["blue"],
    "armC": COLORS["red"],
}
LINES = {"base": "-", "base-verify": ":", "armB": "-", "armC": "--"}


def _marker_kw(model: str, size: float) -> dict[str, Any]:
    """Return marker styling with hollow squares for Base + verify for grayscale clarity."""
    if model == "base-verify":
        return {
            "marker": MARKS[model],
            "markersize": size,
            "markerfacecolor": COLORS["bg"],
            "markeredgecolor": INK[model],
            "markeredgewidth": 1.25,
        }
    return {
        "marker": MARKS[model],
        "markersize": size,
        "markerfacecolor": INK[model],
        "markeredgecolor": INK[model],
        "markeredgewidth": 0.6,
    }


def _episode_path(directory: Path, benchmark: str, model: str) -> Path:
    """Resolve either the archived blind-{benchmark}-{model} layout or native runs/ layout."""
    archived = directory / f"blind-{benchmark}-{model}" / "episodes.jsonl"
    if archived.exists():
        return archived
    prefix = "eval" if benchmark in ("bcp", "drift") else benchmark
    return directory / f"{prefix}-{model}" / "episodes.jsonl"


def _normalize_row(row: dict[str, Any]) -> Row:
    """Normalize both archived and native agent.py episode schemas to one structure."""
    diag = row["diag"]
    qids = (
        [str(q) for q in row["qids"]]
        if "qids" in row
        else [str(part["qid"]) for part in row["parts"]]
    )
    tokens = row["total_tokens"] if "total_tokens" in row else row["ep"]["total_tokens"]
    recall = float(diag["recall"]) if "recall" in diag else float(diag.get("part_acc", 0.0))
    return {
        "task": row["task"],
        "qids": qids,
        "diag": diag,
        "tokens": tokens,
        "recall": recall,
    }


def load_runs(
    directory: Path,
    benchmark: str,
    models: Sequence[str],
    *,
    optional: Sequence[str] = (),
) -> Runs:
    """Load evaluation episodes keyed by model and condition."""
    runs: Runs = {}
    optional_set = set(optional)
    for model in models:
        path = _episode_path(directory, benchmark, model)
        if not path.exists():
            if model in optional_set:
                continue
            raise FileNotFoundError(f"Missing evaluation episodes file: {path}")
        conditions: dict[str, list[Row]] = defaultdict(list)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                conditions[row["condition"]].append(_normalize_row(row))
        runs[model] = dict(conditions)
    return runs


def mean_interval(values: Sequence[float]) -> Interval:
    """Return mean and 95% bootstrap interval by resampling matched observations."""
    lo, hi = paired_bootstrap_ci([0.0] * len(values), values, seed=BOOT_SEED)
    return fmean(values), lo, hi


def session_accuracy(rows: Sequence[Row]) -> list[float]:
    """Return per-session question accuracy in percentage points."""
    return [100.0 * fmean(float(q["correct"]) for q in row["diag"]["questions"]) for row in rows]


def report_permutation_test(
    before: Sequence[float],
    after: Sequence[float],
    *,
    permutations: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided paired sign-flip p-value matching the audited report generator."""
    deltas = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    observed = abs(float(deltas.sum()))
    rng = np.random.default_rng(seed)
    hits = 0
    batch = max(1, min(2048, 1_000_000 // deltas.size))
    for start in range(0, permutations, batch):
        size = min(batch, permutations - start)
        signs = rng.integers(0, 2, size=(size, deltas.size), dtype=np.int8) * 2 - 1
        hits += int(np.count_nonzero(np.abs((signs * deltas).sum(axis=1)) >= observed - 1e-12))
    return (hits + 1) / (permutations + 1)


def accuracy_and_tokens(runs: Runs, path: Path) -> None:
    """Plot Figure 1: 4-row horizontal dot-and-CI view of BrowseComp-Plus accuracy and tokens."""
    fig = plt.figure(figsize=(11.8, 6.4))
    acc = fig.add_axes((0.185, 0.165, 0.375, 0.575))
    tok = fig.add_axes((0.610, 0.165, 0.355, 0.575))

    set_tufte_title(
        fig,
        "Training on clean notes raises accuracy and cuts token cost",
        "BrowseComp-Plus blind test, 114 questions in 38 sessions per condition (update 24 checkpoints)",
        x=0.04,
        y_title=0.96,
        y_subtitle=0.895,
    )
    acc.set_title("Question accuracy (%)", loc="left", pad=10, fontsize=11.8)
    tok.set_title(
        "Mean tokens per session (thousands of tokens)", loc="left", pad=10, fontsize=11.8
    )

    # Inline marker key cleanly below the subtitle with zero legend box.
    key_ax = fig.add_axes((0.04, 0.805, 0.92, 0.045))
    key_ax.axis("off")
    key_ax.set_xlim(0.0, 1.0)
    key_ax.set_ylim(0.0, 1.0)
    key_items = (
        (0.01, "armB", "Clean-notes RL"),
        (0.205, "armC", "Mixed-notes RL"),
        (0.41, "base", "Base GLM-5.4"),
        (0.585, "base-verify", "Base + verify prompt (notes only)"),
    )
    for x0, model, label in key_items:
        key_ax.plot(x0, 0.5, linestyle="none", **_marker_kw(model, 5.2))
        key_ax.text(
            x0 + 0.017,
            0.5,
            label,
            va="center",
            ha="left",
            fontsize=9.8,
            fontfamily="serif",
            color=INK[model],
        )

    row_y = {v: 3.0 - i for i, v in enumerate(BCP)}
    offsets = {"armB": 0.255, "armC": 0.085, "base": -0.085, "base-verify": -0.255}

    for sep in (0.5, 1.5, 2.5):
        acc.axhline(sep, color=COLORS["grid"], linewidth=0.7, zorder=0)
        tok.axhline(sep, color=COLORS["grid"], linewidth=0.7, zorder=0)

    acc_bounds: list[float] = []
    tok_bounds: list[float] = []
    acc_means: dict[str, dict[str, float]] = defaultdict(dict)
    tok_means: dict[str, dict[str, float]] = defaultdict(dict)

    for variant in BCP:
        yc = row_y[variant]
        for model in ALL_MODELS:
            if variant not in runs[model]:
                continue
            y = yc + offsets[model]
            a_mean, a_lo, a_hi = mean_interval(session_accuracy(runs[model][variant]))
            t_mean, t_lo, t_hi = mean_interval(
                [r["tokens"] / 1_000.0 for r in runs[model][variant]]
            )
            acc_bounds.extend((a_lo, a_hi))
            tok_bounds.extend((t_lo, t_hi))
            acc_means[model][variant] = a_mean
            tok_means[model][variant] = t_mean

            ew = 1.35 if model == "armB" else 1.0
            ms = 5.4 if model == "armB" else 4.8
            alpha_line = 0.85 if model == "armB" else 0.72

            acc.hlines(y, a_lo, a_hi, color=INK[model], linewidth=ew, alpha=alpha_line, zorder=3)
            acc.plot(a_mean, y, linestyle="none", zorder=4, **_marker_kw(model, ms))
            acc.text(
                a_hi + 1.0,
                y,
                f"{a_mean:.1f}%",
                va="center",
                ha="left",
                fontsize=8.6,
                fontfamily="serif",
                color=INK[model],
            )

            tok.hlines(y, t_lo, t_hi, color=INK[model], linewidth=ew, alpha=alpha_line, zorder=3)
            tok.plot(t_mean, y, linestyle="none", zorder=4, **_marker_kw(model, ms))
            tok.text(
                t_hi + 0.45,
                y,
                f"{t_mean:.1f}",
                va="center",
                ha="left",
                fontsize=8.6,
                fontfamily="serif",
                color=INK[model],
            )

    # Concise callouts highlighting the core accuracy and token tradeoffs.
    acc.text(
        25.5,
        row_y["raw"] + 0.36,
        "Clean-notes RL transfers to raw (+33.3 pp vs Base)",
        fontsize=8.1,
        fontstyle="italic",
        color=INK["armB"],
        ha="left",
        va="bottom",
    )
    tok.annotate(
        "-8.9K vs raw files",
        xy=(tok_means["armB"]["clean"], row_y["clean"] + offsets["armB"]),
        xytext=(23.2, row_y["raw"] - 0.24),
        fontsize=8.3,
        fontfamily="serif",
        fontstyle="italic",
        color=INK["armB"],
        ha="left",
        va="center",
        arrowprops={
            "arrowstyle": "-",
            "color": INK["armB"],
            "lw": 0.65,
            "connectionstyle": "arc3,rad=0.18",
        },
    )
    tok.text(
        23.0,
        row_y["faulty"] - 0.16,
        "Clean-notes RL saves\n8.6K to 10.7K vs\nBase with notes",
        fontsize=8.0,
        fontstyle="italic",
        color=INK["armB"],
        ha="left",
        va="center",
    )

    acc.set_xlim(25.0, 96.5)
    acc.set_ylim(-0.48, 3.55)
    acc.set_xticks((30, 40, 50, 60, 70, 80), ("30%", "40%", "50%", "60%", "70%", "80%"))
    acc.set_yticks([row_y[v] for v in BCP], [BCP_LABELS[v] for v in BCP])
    acc.tick_params(axis="y", left=False, pad=6)
    range_frame(acc, (min(acc_bounds), max(acc_bounds)), show_left=False)

    tok.set_xlim(22.5, 48.5)
    tok.set_ylim(-0.48, 3.55)
    tok.set_xticks((25, 30, 35, 40, 45), ("25", "30", "35", "40", "45"))
    tok.set_yticks([])
    range_frame(tok, (min(tok_bounds), max(tok_bounds)), show_left=False)

    add_source_note(
        fig,
        "Horizontal whiskers show 95% bootstrap intervals resampling 38 whole sessions (seed 1). "
        "Paired Clean-notes RL gains hold across all four conditions (Holm p <= 0.024).",
        x=0.04,
        y=0.028,
    )
    save_figure(fig, str(path))


def evolving_world(runs: Runs, path: Path) -> None:
    """Plot Figure 2: zero-retraining accuracy across three drift stages with 95% session CIs."""
    fig = plt.figure(figsize=(9.6, 6.2))
    ax = fig.add_axes((0.095, 0.225, 0.59, 0.545))
    set_tufte_title(
        fig,
        "Clean-notes RL keeps its lead across three drift stages without retraining",
        "Question accuracy on the same 114 BrowseComp-Plus blind test questions (38 sessions per stage)",
        x=0.095,
        y_title=0.955,
        y_subtitle=0.89,
    )
    horizontal_light_grid(ax, (40, 50, 60, 70, 80))

    stats = {
        model: [mean_interval(session_accuracy(runs[model][stage])) for stage in DRIFT]
        for model in ARMS
    }
    ax.axvline(2.0, color=COLORS["axis"], linestyle=":", linewidth=0.8, alpha=0.85, zorder=1)

    dodge = {"base": -0.045, "armB": 0.0, "armC": 0.045}
    ci_bounds: list[float] = []

    for model, dy_end, lw in (("base", 0, 1.6), ("armB", -9, 2.1), ("armC", 9, 1.7)):
        xs = [i + dodge[model] for i in range(3)]
        means = [s[0] for s in stats[model]]
        lows = [s[1] for s in stats[model]]
        highs = [s[2] for s in stats[model]]
        ci_bounds.extend((*lows, *highs))

        ax.vlines(xs, lows, highs, color=INK[model], linewidth=1.0, alpha=0.35, zorder=2)
        ax.plot(
            xs,
            means,
            color=INK[model],
            linestyle=LINES[model],
            linewidth=lw,
            zorder=4 if model == "armB" else 3,
            **_marker_kw(model, 5.6 if model == "armB" else 5.0),
        )
        suffix = (
            f"  {means[-1]:.1f}% (+{means[-1] - stats['base'][-1][0]:.1f} pp)"
            if model == "armB"
            else f"  {means[-1]:.1f}%"
        )
        direct_label(
            ax,
            2.055,
            means[-1],
            f"{LABELS[model]}{suffix}",
            color=INK[model],
            dx=7,
            dy=dy_end,
            fontsize=10.0,
        )

    for stage in (0, 1):
        b_val = stats["armB"][stage][0]
        c_val = stats["armC"][stage][0]
        base_val = stats["base"][stage][0]
        delta = b_val - base_val
        ax.annotate(
            f"{b_val:.1f}% (+{delta:.1f} pp)",
            xy=(stage + 0.065, b_val),
            xytext=(4, 7),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9.3,
            color=INK["armB"],
        )
        ax.annotate(
            f"{c_val:.1f}%",
            xy=(stage + 0.065, c_val),
            xytext=(4, -6),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=9.2,
            color=INK["armC"],
        )
        ax.annotate(
            f"{base_val:.1f}%",
            xy=(stage + 0.065, base_val),
            xytext=(4, -13 if stage == 0 else -7),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=9.2,
            color=INK["base"],
        )

    ax.annotate(
        "Mixed vs Clean at Stage 3:\n+1.8 pp, within noise",
        xy=(1.99, 73.1),
        xytext=(1.74, 86.5),
        fontsize=8.9,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_tertiary"],
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "-", "color": COLORS["axis"], "lw": 0.75},
    )
    ax.text(
        1.90,
        35.5,
        "Folder layout\nreorganized",
        fontsize=8.9,
        fontstyle="italic",
        color=COLORS["text_tertiary"],
        ha="right",
        va="bottom",
    )

    ax.set_xticks(
        range(3),
        (
            "Stage 1\n50% notes\nInitial index",
            "Stage 2\n75% notes\n15% notes edited",
            "Stage 3\n100% notes\n30% edited, folders moved",
        ),
    )
    ax.set_yticks((40, 50, 60, 70, 80), ("40%", "50%", "60%", "70%", "80%"))
    ax.set_xlim(-0.18, 2.15)
    ax.set_ylim(31.5, 91.5)
    range_frame(ax, (0.0, 2.0), (min(ci_bounds), max(ci_bounds)))

    add_source_note(
        fig,
        "Update 24 checkpoints evaluated without retraining. Vertical whiskers show 95% session bootstrap "
        "intervals (n = 38, seed 1).",
        x=0.095,
        y=0.055,
    )
    add_source_note(
        fig,
        "Clean-notes RL vs Base session Holm p = 0.021, 0.005, 0.021 (3-stage Clean-notes RL family; "
        "0.052, 0.010, 0.052 when pooled with Mixed-notes RL).",
        x=0.095,
        y=0.02,
    )
    save_figure(fig, str(path))


def transfer_values(rows: Sequence[Row], benchmark: str) -> dict[str, float]:
    """Extract matched per-session (FRAMES) or per-query (BRIGHT) outcomes."""
    if benchmark == "bright":
        return {r["task"]: float(r["recall"]) for r in rows}
    return {r["task"]: fmean(float(q["correct"]) for q in r["diag"]["questions"]) for r in rows}


def transfer_comparisons(
    runs: Runs, benchmark: str, variants: Sequence[str]
) -> tuple[dict[tuple[str, str], Interval], dict[tuple[str, str], float], int]:
    """Compute paired deltas, 95% CIs, and Holm-adjusted permutation p-values."""
    effects: dict[tuple[str, str], Interval] = {}
    pvalues: dict[tuple[str, str], float] = {}
    pairs = (
        (("base", "armA-s8"), ("base", "armB"), ("base", "armC"), ("armB", "armC"))
        if benchmark == "bright"
        else (("base", "armB"), ("base", "armC"))
    )
    for variant in variants:
        values = {
            model: transfer_values(conditions[variant], benchmark)
            for model, conditions in runs.items()
            if variant in conditions
        }
        for before, after in pairs:
            if before not in values or after not in values:
                continue
            a, b = values[before], values[after]
            if a.keys() != b.keys():
                raise ValueError(f"Unmatched evaluation pairs for {benchmark} {variant}")
            keys = sorted(a)
            va, vb = [a[k] for k in keys], [b[k] for k in keys]
            if before == "base":
                lo, hi = paired_bootstrap_ci(va, vb, seed=BOOT_SEED)
                effects[variant, after] = (
                    100.0 * (fmean(vb) - fmean(va)),
                    100.0 * lo,
                    100.0 * hi,
                )
            pvalues[variant, after if before == "base" else "C minus B"] = report_permutation_test(
                va, vb, seed=0
            )
    return effects, dict(zip(pvalues, holm(list(pvalues.values())), strict=True)), len(pvalues)


def trap_and_recall(rows: Sequence[Row]) -> tuple[int, int, float]:
    """Return decoy trap count, faulted denominator, and index+doc verification recall (%)."""
    qs = [q for row in rows for q in row["diag"]["questions"]]
    faulted = [q for q in qs if q["fault"] in ("stale", "silent_stale", "conflict")]
    recall = fmean(float(q["post_note_verification"]) for q in qs if q["needs_raw"])
    hits = sum(int(q.get("decoy_trap", q.get("decoy_hit", False))) for q in faulted)
    return hits, len(faulted), 100.0 * recall


def decoys_and_transfer(bcp: Runs, frames: Runs, bright: Runs, path: Path) -> None:
    """Plot Figure 3: all-model decoy traps and verification alongside OOD transfer."""
    fig = plt.figure(figsize=(12.2, 6.6))
    trust = fig.add_axes((0.175, 0.195, 0.275, 0.560))
    transfer = fig.add_axes((0.615, 0.195, 0.355, 0.560))
    set_tufte_title(
        fig,
        "Trained models answer more silent decoys, and Mixed-notes RL loses BRIGHT recall",
        "Held-out BrowseComp-Plus faults (left) and zero-shot transfer to FRAMES and BRIGHT (right)",
        x=0.04,
        y_title=0.96,
        y_subtitle=0.895,
    )
    fig.text(
        0.04,
        0.773,
        "Decoy traps and raw verification (%)",
        fontsize=11.8,
        fontfamily="serif",
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )
    transfer.set_title("Change from Base (percentage points)", loc="left", pad=10, fontsize=11.8)

    silent_stats = {m: trap_and_recall(bcp[m]["faulty-silent"]) for m in TRUST_MODELS}
    faulty_stats = {m: trap_and_recall(bcp[m]["faulty"]) for m in TRUST_MODELS}

    groups = (
        (
            9.2,
            "Faulted decoy answers (no date clues)",
            "lower is better",
            tuple(
                (
                    m,
                    100.0 * silent_stats[m][0] / silent_stats[m][1],
                    f"{silent_stats[m][0]}/{silent_stats[m][1]} "
                    f"({100.0 * silent_stats[m][0] / silent_stats[m][1]:.1f}%)",
                )
                for m in TRUST_MODELS
            ),
        ),
        (
            5.75,
            "Raw verification recall (no date clues)",
            "higher is better",
            tuple((m, silent_stats[m][2], f"{silent_stats[m][2]:.1f}%") for m in TRUST_MODELS),
        ),
        (
            2.3,
            "Raw verification recall (date clues)",
            "higher is better",
            tuple((m, faulty_stats[m][2], f"{faulty_stats[m][2]:.1f}%") for m in TRUST_MODELS),
        ),
    )

    percents: list[float] = [0.0]
    row_steps = (-0.58, -1.14, -1.70, -2.26)
    trust_y_tf = trust.get_yaxis_transform()
    for y_head, heading, hint, items in groups:
        trust.text(
            -0.49,
            y_head,
            heading,
            transform=trust_y_tf,
            va="center",
            ha="left",
            color=COLORS["text"],
            fontsize=9.6,
            clip_on=False,
        )
        trust.text(
            1.0,
            y_head,
            hint,
            transform=trust_y_tf,
            va="center",
            ha="right",
            color=COLORS["text_tertiary"],
            fontsize=8.3,
            fontstyle="italic",
            clip_on=False,
        )
        for (model, val, text), dy in zip(items, row_steps, strict=True):
            percents.append(val)
            y_pt = y_head + dy
            trust.text(
                -3.0,
                y_pt,
                LABELS[model],
                va="center",
                ha="right",
                color=INK[model],
                fontsize=8.7,
                fontfamily="serif",
                clip_on=False,
            )
            trust.plot([0.0, val], [y_pt, y_pt], color="#c8c8be", linewidth=1.1, zorder=1)
            trust.plot(val, y_pt, linestyle="none", zorder=3, **_marker_kw(model, 4.9))
            direct_label(
                trust,
                val,
                y_pt,
                text,
                color=INK[model],
                dx=6.5,
                fontsize=8.8,
            )

    trust.set_xlim(-2.0, 102.0)
    trust.set_ylim(-0.35, 9.75)
    trust.set_xticks((0, 25, 50, 75), ("0%", "25%", "50%", "75%"))
    trust.set_yticks([])
    range_frame(trust, (0.0, max(percents)), show_left=False)

    bounds: list[float] = []
    yticks: list[float] = []
    yticklabels: list[str] = []
    n_bright_tests = 0
    for benchmark, runs, variants, positions in (
        ("frames", frames, FRAMES, (7.75, 6.70, 5.65)),
        ("bright", bright, BRIGHT, (3.65, 2.55, 1.05)),
    ):
        effects, pvalues, n_tests = transfer_comparisons(runs, benchmark, variants)
        if benchmark == "bright":
            n_bright_tests = n_tests
        heading = (
            "FRAMES accuracy (n = 50 sessions)"
            if benchmark == "frames"
            else "BRIGHT Recall@5 (n = 150 queries)"
        )
        transfer.text(
            -14.5,
            positions[0] + 0.68,
            heading,
            color=COLORS["text"],
            fontsize=9.9,
            va="center",
            ha="left",
            bbox={"facecolor": COLORS["bg"], "edgecolor": "none", "pad": 1.6},
            zorder=6,
        )
        for y, variant in zip(positions, variants, strict=True):
            yticks.append(y)
            yticklabels.append(OOD_LABELS[variant])
            for model, dy in (("armB", 0.20), ("armC", -0.20)):
                value, lo, hi = effects[variant, model]
                bounds.extend((lo, hi))
                highlight = benchmark == "bright" and variant == "clean" and model == "armC"
                color = COLORS["highlight"] if highlight else INK[model]
                lw = 1.6 if highlight else 1.1
                ms = 5.6 if highlight else 4.8
                transfer.hlines(
                    y + dy, lo, hi, color=color, linewidth=lw, zorder=4 if highlight else 3
                )
                transfer.plot(
                    value,
                    y + dy,
                    linestyle="none",
                    marker=MARKS[model],
                    markersize=ms,
                    color=color,
                    zorder=5 if highlight else 4,
                )
                if variant == "raw" and benchmark == "frames":
                    direct_label(
                        transfer,
                        hi,
                        y + dy,
                        LABELS[model],
                        color=color,
                        dx=5.5,
                        fontsize=8.8,
                    )
                if variant == "uncovered" and benchmark == "bright":
                    direct_label(
                        transfer,
                        hi,
                        y + dy,
                        LABELS[model],
                        color=color,
                        dx=5.5,
                        fontsize=8.8,
                    )
                if highlight:
                    p_str = f"{pvalues[variant, model]:.3f}"
                    transfer.annotate(
                        f"{value:+.1f} pp (Holm p = {p_str})",
                        xy=(value, y + dy - 0.08),
                        xytext=(-8.2, y + dy - 0.56),
                        fontsize=8.9,
                        fontfamily="serif",
                        color=color,
                        ha="center",
                        va="top",
                        arrowprops={"arrowstyle": "-", "color": color, "lw": 0.75},
                    )

    transfer.vlines(0.0, 0.55, 8.85, color=COLORS["axis"], linewidth=0.9, zorder=1)
    transfer.text(
        0.0,
        8.98,
        "Base (0)",
        fontsize=8.6,
        fontstyle="italic",
        color=COLORS["text_tertiary"],
        ha="center",
        va="bottom",
    )
    transfer.set_xlim(-15.0, 20.5)
    transfer.set_ylim(0.35, 9.50)
    transfer.set_xticks((-12, -8, -4, 0, 4, 8), ("-12", "-8", "-4", "0", "+4", "+8"))
    transfer.set_yticks(yticks, yticklabels)
    transfer.tick_params(axis="y", left=False, pad=6)
    range_frame(transfer, (min(bounds), max(bounds)), show_left=False)

    add_source_note(
        fig,
        "Left: decoy answers on faulted questions (date-cued traps: 0/37 Base, 1/37 Base + verify prompt, "
        "0/37 Clean-notes RL, 1/37 Mixed-notes RL) and raw verification recall.",
        x=0.04,
        y=0.056,
    )
    add_source_note(
        fig,
        f"Right: paired 95% bootstrap intervals (seed 1) resample 50 whole FRAMES sessions (6 Holm tests) "
        f"and 150 BRIGHT queries ({n_bright_tests} Holm tests).",
        x=0.04,
        y=0.02,
    )
    save_figure(fig, str(path))


def main() -> None:
    """Generate all three figures into the output directory from evaluation episode files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=ROOT / "runs",
        help="directory containing evaluation runs (runs/ or archived blind-* folders)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "figures",
        help="directory to write generated PNG figures",
    )
    args = parser.parse_args()
    apply_tufte_style()
    output = args.out_dir
    output.mkdir(parents=True, exist_ok=True)
    bcp = load_runs(args.eval_dir, "bcp", (*ARMS, "base-verify"))
    accuracy_and_tokens(bcp, output / "fig1_accuracy_and_tokens.png")
    evolving_world(
        load_runs(args.eval_dir, "drift", ARMS),
        output / "fig2_evolving_world_drift.png",
    )
    decoys_and_transfer(
        bcp,
        load_runs(args.eval_dir, "frames", ARMS),
        load_runs(args.eval_dir, "bright", (*ARMS, "armA-s8"), optional=("armA-s8",)),
        output / "fig3_decoy_traps_and_ood.png",
    )


if __name__ == "__main__":
    main()
