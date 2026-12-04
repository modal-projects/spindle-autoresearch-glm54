"""Generate three Tufte-style figures for SEC filing search RL on GLM-5.4."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = Path(os.environ.get("TUFTE_STYLE_DIR", str(ROOT.parent / "shared")))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SHARED_DIR))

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

from eval import compare_runs, load_per_query_metrics  # noqa: E402

FIGSIZE = (11.0, 6.3)

# ---------------------------------------------------------------------------
# Embedded verified fallback summaries (full precision from audited JSONL logs)
# ---------------------------------------------------------------------------

FALLBACK_STABILITY: dict[str, Any] = {
    "dev_updates_sc": [0, 4, 8, 12, 16],
    "dev_f4_sc": [45.6814, 46.8358, 49.1859, 50.5287, 50.6123],
    "dev_updates_is": [0, 4, 8, 12],
    "dev_f4_is": [45.6814, 43.6817, 42.2640, 19.9475],
    "train_updates_sc": list(range(1, 17)),
    "train_surp_sc": [
        0.621,
        0.593,
        0.681,
        0.652,
        0.668,
        0.585,
        0.566,
        0.633,
        0.627,
        0.599,
        0.651,
        0.604,
        0.646,
        0.596,
        0.648,
        0.573,
    ],
    "train_updates_is": list(range(1, 13)),
    "train_surp_is": [
        0.637,
        0.592,
        0.699,
        0.695,
        0.711,
        0.698,
        0.702,
        0.798,
        0.914,
        1.001,
        1.426,
        1.898,
    ],
    "test64_base_f4": 43.7469,
    "test64_rows": [
        {
            "label": "Score centering (16 updates)",
            "abs_f4": 49.8266,
            "delta": 6.0797,
            "lo": 2.0100,
            "hi": 10.1071,
            "p": 0.0057,
            "role": "sc_final",
        },
        {
            "label": "Score centering (12 updates)",
            "abs_f4": 47.5351,
            "delta": 3.7882,
            "lo": -1.5082,
            "hi": 8.8797,
            "p": 0.1674,
            "role": "sc_mid",
        },
        {
            "label": "Standard IS (12 updates)",
            "abs_f4": 14.9507,
            "delta": -28.7962,
            "lo": -34.91,
            "hi": -23.08,
            "p": 0.0001,
            "role": "is_final",
        },
    ],
}

FALLBACK_HARNESS: dict[str, Any] = {
    "bm25_top10_f4": 10.389100,
    "v1_empty_pct": 17.968750,
    "v2_empty_pct": 10.937500,
    "overall_delta_pp": 6.988692,
    "overall_p": 0.000700,
    "strata": [
        {"label": "All 64 dev queries", "v1": 43.756590, "v2": 50.745282},
        {"label": "3-fact (32 queries)", "v1": 55.669443, "v2": 66.590646},
        {"label": "5-fact (20 queries)", "v1": 33.289892, "v2": 36.910691},
        {"label": "7-fact (12 queries)", "v1": 29.433480, "v2": 31.548631},
    ],
}

FALLBACK_REPLAY: dict[str, Any] = {
    "caps_k": [32.768, 49.152, 65.536, 98.304, 131.072],
    "dev_all_f4": [39.999584, 44.452093, 46.659412, 47.899264, 47.899264],
    "train7_f4": [27.075805, 31.089761, 33.199085, 35.017423, 35.017423],
    "dev7_f4": [21.038438, 26.401819, 27.603785, 28.784341, 28.784341],
    "dev_all_loss_49k": 3.447172,
    "dev_all_loss_64k": 1.239852,
    "train7_loss_49k": 3.927662,
}

FALLBACK_TEST64_ARMS: list[dict[str, Any]] = [
    {
        "label": "Score centering, 16 updates\n(64K setup, locked)",
        "mean_delta": 6.0797,
        "mean_lo": 2.0100,
        "mean_hi": 10.1071,
        "mean_p": 0.0057,
        "best_delta": 5.6880,
        "best_lo": -0.1025,
        "best_hi": 10.9264,
        "best_p": 0.0489,
        "highlight": "sc",
        "note": "",
    },
    {
        "label": "Score centering, 12 updates\n(64K setup)",
        "mean_delta": 3.7882,
        "mean_lo": -1.5082,
        "mean_hi": 8.8797,
        "mean_p": 0.1674,
        "best_delta": 5.5835,
        "best_lo": -1.4213,
        "best_hi": 12.2141,
        "best_p": 0.1221,
        "highlight": "neutral",
        "note": "",
    },
    {
        "label": "Pure RL, 6 updates\n(256K setup, dev-selected)",
        "mean_delta": 0.98,
        "mean_lo": -4.20,
        "mean_hi": 6.00,
        "mean_p": 0.712,
        "best_delta": -0.20,
        "best_lo": -6.70,
        "best_hi": 6.30,
        "best_p": 0.954,
        "highlight": "neutral",
        "note": "dev +8.8 pp shrank to +1.0 pp",
    },
    {
        "label": "SFT then RL, 8 updates\n(256K setup, dev-selected)",
        "mean_delta": -0.86,
        "mean_lo": -5.80,
        "mean_hi": 3.90,
        "mean_p": 0.735,
        "best_delta": -0.33,
        "best_lo": -7.80,
        "best_hi": 7.00,
        "best_p": 0.932,
        "highlight": "neutral",
        "note": "",
    },
    {
        "label": "Winner SFT only\n(64K model vs 256K base)",
        "mean_delta": -3.56,
        "mean_lo": -8.00,
        "mean_hi": 1.00,
        "mean_p": 0.129,
        "best_delta": -3.64,
        "best_lo": -11.00,
        "best_hi": 3.70,
        "best_p": 0.344,
        "highlight": "muted",
        "note": "mixed serving setups",
    },
    {
        "label": "Base 8 tries vs 4 tries\n(256K setup, no training)",
        "mean_delta": -1.28,
        "mean_lo": -3.90,
        "mean_hi": 1.30,
        "mean_p": 0.340,
        "best_delta": 8.60,
        "best_lo": 4.40,
        "best_hi": 13.60,
        "best_p": 0.0001,
        "highlight": "draw",
        "note": "",
    },
]


def _fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _fmt_pct1(val: float) -> str:
    # Half-up 1-decimal percentage formatting matching audited tables (e.g., 43.757 -> 43.8%).
    return f"{np.floor(val * 10.0 + 0.5 + 1e-9) / 10.0:.1f}%"


def _fmt_signed1(val: float) -> str:
    rounded = np.floor(abs(val) * 10.0 + 0.5 + 1e-9) / 10.0
    if rounded == 0.0:
        return "0.0"
    return f"{'+' if val >= 0 else '-'}{rounded:.1f}"


def _require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing expected {description}: {path}")
    return path


def _cap_loss(cap_entry: Mapping[str, Any]) -> float:
    if "f4_loss_vs_top" in cap_entry:
        return float(cap_entry["f4_loss_vs_top"])
    if "f4_loss_vs_131072" in cap_entry:
        return float(cap_entry["f4_loss_vs_131072"])
    raise KeyError("Expected 'f4_loss_vs_top' or 'f4_loss_vs_131072' in replay cap entry")


# ---------------------------------------------------------------------------
# Optional raw JSONL/JSON loaders overriding embedded fallbacks
# ---------------------------------------------------------------------------


def _load_stability_data(stability_dir: Path | None) -> dict[str, Any]:
    """Load stability curves from public evals/ and runs/ directories.

    Expected layout under `stability_dir`:
    - `evals/dev64_base/results.jsonl`, `evals/dev64_sc_u{04,08,12,16}/results.jsonl`
    - `evals/dev64_is_u{04,08,12}/results.jsonl`
    - `evals/test64_base/results.jsonl`, `evals/test64_sc_u{12,16}/results.jsonl`,
      `evals/test64_is_u12/results.jsonl`
    - `runs/sc_v1/metrics.jsonl`, `runs/is_v1/metrics.jsonl`
    """
    if stability_dir is None:
        return FALLBACK_STABILITY
    evals = stability_dir / "evals"
    runs = stability_dir / "runs"

    def mean_f4(tag: str) -> float:
        path = _require_file(evals / tag / "results.jsonl", f"stability eval ({tag})")
        per_q = load_per_query_metrics(path)
        return 100.0 * float(np.mean([v["f4"] for v in per_q.values()]))

    def train_surp(run_name: str) -> tuple[list[int], list[float]]:
        path = _require_file(runs / run_name / "metrics.jsonl", f"training metrics ({run_name})")
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            raise ValueError(f"Empty training metrics file: {path}")
        if "update" in rows[0] and "mean_surprisal" in rows[0]:
            return (
                [int(r["update"]) for r in rows],
                [float(r["mean_surprisal"]) for r in rows],
            )
        conf = [r for r in rows if r.get("update_confirmed") == 1.0]
        if not conf:
            raise ValueError(f"Unrecognized metrics schema in {path}")
        return (
            [int(r["confirmed_updates"]) for r in conf],
            [float(r["train_raw/sample_surprisal"]) for r in conf],
        )

    base_dev = mean_f4("dev64_base")
    sc_dev = [base_dev] + [mean_f4(f"dev64_sc_u{u:02d}") for u in (4, 8, 12, 16)]
    is_dev = [base_dev] + [mean_f4(f"dev64_is_u{u:02d}") for u in (4, 8, 12)]
    u_sc, surp_sc = train_surp("sc_v1")
    u_is, surp_is = train_surp("is_v1")

    base_t = _require_file(evals / "test64_base/results.jsonl", "blind test64 base eval")
    sc16 = compare_runs(
        base_t, _require_file(evals / "test64_sc_u16/results.jsonl", "blind test64 SC u16 eval")
    )["metrics"]["f4"]
    sc12 = compare_runs(
        base_t, _require_file(evals / "test64_sc_u12/results.jsonl", "blind test64 SC u12 eval")
    )["metrics"]["f4"]
    is12 = compare_runs(
        base_t, _require_file(evals / "test64_is_u12/results.jsonl", "blind test64 IS u12 eval")
    )["metrics"]["f4"]

    return {
        "dev_updates_sc": [0, 4, 8, 12, 16],
        "dev_f4_sc": sc_dev,
        "dev_updates_is": [0, 4, 8, 12],
        "dev_f4_is": is_dev,
        "train_updates_sc": u_sc,
        "train_surp_sc": surp_sc,
        "train_updates_is": u_is,
        "train_surp_is": surp_is,
        "test64_base_f4": 100.0 * sc16["base"],
        "test64_rows": [
            {
                "label": "Score centering (16 updates)",
                "abs_f4": 100.0 * sc16["candidate"],
                "delta": 100.0 * sc16["delta"],
                "lo": 100.0 * sc16["ci95"][0],
                "hi": 100.0 * sc16["ci95"][1],
                "p": sc16["p_signflip"],
                "role": "sc_final",
            },
            {
                "label": "Score centering (12 updates)",
                "abs_f4": 100.0 * sc12["candidate"],
                "delta": 100.0 * sc12["delta"],
                "lo": 100.0 * sc12["ci95"][0],
                "hi": 100.0 * sc12["ci95"][1],
                "p": sc12["p_signflip"],
                "role": "sc_mid",
            },
            {
                "label": "Standard IS (12 updates)",
                "abs_f4": 100.0 * is12["candidate"],
                "delta": 100.0 * is12["delta"],
                "lo": 100.0 * is12["ci95"][0],
                "hi": 100.0 * is12["ci95"][1],
                "p": is12["p_signflip"],
                "role": "is_final",
            },
        ],
    }


def _load_harness_data(harness_dir: Path | None) -> dict[str, Any]:
    if harness_dir is None:
        return FALLBACK_HARNESS
    path = _require_file(harness_dir / "dev_zero_analysis.json", "Harness V1/V2 analysis JSON")
    raw = json.loads(path.read_text(encoding="utf-8"))
    v1, v2 = raw["arms"]["V1"], raw["arms"]["V2"]
    f4_c = raw["contrasts"]["V2 vs V1 zero-shot"]["f4"]
    return {
        "bm25_top10_f4": 100.0 * raw["lexical"]["10"]["f4"],
        "v1_empty_pct": 100.0 * v1["all"]["empty_curation"],
        "v2_empty_pct": 100.0 * v2["all"]["empty_curation"],
        "overall_delta_pp": 100.0 * f4_c["effect"],
        "overall_p": f4_c["p_holm"],
        "strata": [
            {
                "label": "All 64 dev queries",
                "v1": 100.0 * v1["all"]["f4"],
                "v2": 100.0 * v2["all"]["f4"],
            },
            {
                "label": "3-fact (32 queries)",
                "v1": 100.0 * v1["3_fact"]["f4"],
                "v2": 100.0 * v2["3_fact"]["f4"],
            },
            {
                "label": "5-fact (20 queries)",
                "v1": 100.0 * v1["5_fact"]["f4"],
                "v2": 100.0 * v2["5_fact"]["f4"],
            },
            {
                "label": "7-fact (12 queries)",
                "v1": 100.0 * v1["7_fact"]["f4"],
                "v2": 100.0 * v2["7_fact"]["f4"],
            },
        ],
    }


def _resolve_replay_file(base_dir: Path, filename: str) -> Path:
    for candidate in (base_dir / filename, base_dir / "results" / filename):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Missing expected replay report '{filename}' in {base_dir} (or {base_dir / 'results'})"
    )


def _load_replay_data(replay_dir: Path | None, stability_dir: Path | None = None) -> dict[str, Any]:
    source_dir = replay_dir if replay_dir is not None else stability_dir
    if source_dir is None:
        return FALLBACK_REPLAY
    d_path = _resolve_replay_file(source_dir, "truncation_dev64.json")
    t_path = _resolve_replay_file(source_dir, "truncation_train7.json")
    dev = json.loads(d_path.read_text(encoding="utf-8"))["strata"]
    tr_strata = json.loads(t_path.read_text(encoding="utf-8"))["strata"]
    tr7 = tr_strata["all"] if "all" in tr_strata else tr_strata["7"]
    caps = ("32768", "49152", "65536", "98304", "131072")
    return {
        "caps_k": [int(c) / 1000.0 for c in caps],
        "dev_all_f4": [100.0 * dev["all"]["caps"][c]["f4"] for c in caps],
        "train7_f4": [100.0 * tr7["caps"][c]["f4"] for c in caps],
        "dev7_f4": [100.0 * dev["7"]["caps"][c]["f4"] for c in caps],
        "dev_all_loss_49k": 100.0 * _cap_loss(dev["all"]["caps"]["49152"]),
        "dev_all_loss_64k": 100.0 * _cap_loss(dev["all"]["caps"]["65536"]),
        "train7_loss_49k": 100.0 * _cap_loss(tr7["caps"]["49152"]),
    }


def _load_test64_arms(
    stability_dir: Path | None, search_rl_dir: Path | None
) -> list[dict[str, Any]]:
    rows = [dict(r) for r in FALLBACK_TEST64_ARMS]
    if stability_dir is not None:
        evals = stability_dir / "evals"
        base_t = _require_file(evals / "test64_base/results.jsonl", "blind test64 base eval")
        for idx, tag in ((0, "test64_sc_u16"), (1, "test64_sc_u12")):
            cand = _require_file(evals / tag / "results.jsonl", f"blind test64 eval ({tag})")
            cmp = compare_runs(base_t, cand)["metrics"]
            rows[idx]["mean_delta"] = 100.0 * cmp["f4"]["delta"]
            rows[idx]["mean_lo"] = 100.0 * cmp["f4"]["ci95"][0]
            rows[idx]["mean_hi"] = 100.0 * cmp["f4"]["ci95"][1]
            rows[idx]["mean_p"] = cmp["f4"]["p_signflip"]
            rows[idx]["best_delta"] = 100.0 * cmp["best_f4"]["delta"]
            rows[idx]["best_lo"] = 100.0 * cmp["best_f4"]["ci95"][0]
            rows[idx]["best_hi"] = 100.0 * cmp["best_f4"]["ci95"][1]
            rows[idx]["best_p"] = cmp["best_f4"]["p_signflip"]
    if search_rl_dir is not None:
        stats_path = _require_file(
            search_rl_dir / "test64_statistics.json", "256K blind test64 statistics JSON"
        )
        sr = json.loads(stats_path.read_text(encoding="utf-8"))["comparisons"]
        for idx, key in (
            (2, "pure_grpo_vs_base4"),
            (3, "rft_grpo_vs_base4"),
            (4, "rft_vs_base4"),
            (5, "base8_vs_base4"),
        ):
            ov = sr[key]["by_fact_count"]["all"]
            mf4, bf4 = ov["mean_f4"], ov["best_f4"]
            rows[idx]["mean_delta"] = 100.0 * mf4["estimate"]
            rows[idx]["mean_lo"] = 100.0 * mf4["ci95_rounded"][0]
            rows[idx]["mean_hi"] = 100.0 * mf4["ci95_rounded"][1]
            rows[idx]["mean_p"] = float(
                mf4["p_value_rounded"]
                if mf4["p_value_rounded"] is not None
                else mf4["p_value_bounds"][1]
            )
            rows[idx]["best_delta"] = 100.0 * bf4["estimate"]
            rows[idx]["best_lo"] = 100.0 * bf4["ci95_rounded"][0]
            rows[idx]["best_hi"] = 100.0 * bf4["ci95_rounded"][1]
            rows[idx]["best_p"] = float(
                bf4["p_value_rounded"]
                if bf4["p_value_rounded"] is not None
                else bf4["p_value_bounds"][1]
            )
    return rows


# ---------------------------------------------------------------------------
# Figure 1: Score centering vs plain IS (dev trajectory + surprisal + blind test)
# ---------------------------------------------------------------------------


def make_fig1(data: dict[str, Any], out_path: Path) -> None:
    fig = plt.figure(figsize=FIGSIZE)
    set_tufte_title(
        fig,
        "Score centering raises blind test F4 by 6.1 pp, while standard IS collapses",
        "Matched RL runs on 2.12M SEC filing chunks (16 queries x 8 tries, 64K context)",
        x=0.055,
        y_title=0.968,
        y_subtitle=0.908,
    )

    # Left column: two stacked small multiples sharing x-axis (no dual y-axes).
    ax_f4 = fig.add_axes((0.085, 0.500, 0.375, 0.300))
    ax_surp = fig.add_axes((0.085, 0.160, 0.375, 0.255))
    # Right column: blind test64 paired forest plot.
    ax_test = fig.add_axes((0.575, 0.160, 0.385, 0.640))

    # Top-left: dev64 F4 trajectory
    ax_f4.set_title("Development mean F4 (%)", loc="left", pad=8, fontsize=11.5)
    horizontal_light_grid(ax_f4, (20, 30, 40, 50))
    base_dev = data["dev_f4_sc"][0]
    ax_f4.axhline(base_dev, color=COLORS["muted"], linestyle=":", linewidth=1.0, zorder=1)
    ax_f4.plot(
        data["dev_updates_sc"],
        data["dev_f4_sc"],
        color=COLORS["blue"],
        marker="o",
        markersize=5.0,
        linewidth=2.0,
        zorder=4,
    )
    ax_f4.plot(
        data["dev_updates_is"],
        data["dev_f4_is"],
        color=COLORS["red"],
        linestyle="--",
        marker="^",
        markersize=5.2,
        linewidth=1.8,
        zorder=3,
    )
    direct_label(
        ax_f4,
        16,
        data["dev_f4_sc"][-1],
        f"Score centering\n{_fmt_pct1(data['dev_f4_sc'][-1])} (+4.9 pp)",
        color=COLORS["blue"],
        dx=6,
        dy=5,
        fontsize=9.2,
    )
    direct_label(
        ax_f4,
        12,
        data["dev_f4_is"][-1],
        f"Standard IS\n{_fmt_pct1(data['dev_f4_is'][-1])} (-25.7 pp)",
        color=COLORS["red"],
        dx=6,
        dy=0,
        fontsize=9.2,
    )
    ax_f4.text(
        16.5,
        base_dev - 1.5,
        f"Base {_fmt_pct1(base_dev)}",
        fontsize=8.6,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="top",
    )
    ax_f4.set_xlim(-0.5, 23.2)
    ax_f4.set_ylim(15.0, 57.5)
    ax_f4.set_xticks((0, 4, 8, 12, 16), ("", "", "", "", ""))
    ax_f4.set_yticks((20, 30, 40, 50), ("20%", "30%", "40%", "50%"))
    range_frame(ax_f4, (0, 16), (20, 51))

    # Bottom-left: training sampled-token surprisal
    ax_surp.set_title(
        "Model confusion on its own tokens (surprisal, nats)", loc="left", pad=8, fontsize=11.0
    )
    horizontal_light_grid(ax_surp, (0.6, 1.0, 1.4, 1.8))
    ax_surp.plot(
        data["train_updates_sc"],
        data["train_surp_sc"],
        color=COLORS["blue"],
        marker="o",
        markersize=3.6,
        linewidth=1.8,
        zorder=4,
    )
    ax_surp.plot(
        data["train_updates_is"],
        data["train_surp_is"],
        color=COLORS["red"],
        linestyle="--",
        marker="^",
        markersize=4.0,
        linewidth=1.7,
        zorder=3,
    )
    direct_label(
        ax_surp,
        16,
        data["train_surp_sc"][-1],
        "Score centering\n0.57 to 0.68",
        color=COLORS["blue"],
        dx=6,
        dy=0,
        fontsize=9.0,
    )
    direct_label(
        ax_surp,
        12,
        data["train_surp_is"][-1],
        "Standard IS\n0.80 to 1.90",
        color=COLORS["red"],
        dx=6,
        dy=-2,
        fontsize=9.0,
    )
    ax_surp.text(
        0.5,
        1.64,
        "Note: sampler-trainer KL\nstays near 0.015 in both arms",
        fontsize=8.3,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="center",
    )
    ax_surp.set_xlabel("Optimizer update", fontsize=10.5, labelpad=6)
    ax_surp.set_xlim(-0.5, 23.2)
    ax_surp.set_ylim(0.45, 2.08)
    ax_surp.set_xticks((0, 4, 8, 12, 16), ("0", "4", "8", "12", "16"))
    ax_surp.set_yticks((0.6, 1.0, 1.4, 1.8), ("0.6", "1.0", "1.4", "1.8"))
    range_frame(ax_surp, (0, 16), (0.56, 1.90))

    # Right panel: blind test64 paired delta forest plot (3 contrasts vs Base reference line)
    ax_test.set_title(
        "Blind test change vs Base GLM-5.4 (64 queries)", loc="left", pad=10, fontsize=11.5
    )
    ax_test.vlines(0.0, -0.55, 2.42, color=COLORS["muted"], linestyle=":", linewidth=1.0, zorder=1)
    ax_test.text(
        0.0,
        2.48,
        f"Base {_fmt_pct1(data['test64_base_f4'])}",
        fontsize=8.8,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="center",
        va="bottom",
    )

    rows = [r for r in data["test64_rows"] if r["role"] != "base"]
    ys = [2.0, 1.0, 0.0]
    bounds: list[float] = [0.0]
    for y, row in zip(ys, rows, strict=True):
        role = row["role"]
        if role == "sc_final":
            color, marker, ms, lw = COLORS["blue"], "o", 6.4, 1.9
        elif role == "sc_mid":
            color, marker, ms, lw = COLORS["blue"], "o", 5.4, 1.3
        else:
            color, marker, ms, lw = COLORS["red"], "^", 6.4, 1.9

        ax_test.hlines(y, row["lo"], row["hi"], color=color, linewidth=lw, zorder=3)
        bounds.extend((row["lo"], row["hi"]))
        mfc = COLORS["bg"] if role == "sc_mid" else color
        ax_test.plot(
            row["delta"],
            y,
            marker=marker,
            markersize=ms,
            markerfacecolor=mfc,
            markeredgecolor=color,
            markeredgewidth=1.3,
            linestyle="none",
            zorder=4,
        )

        ax_test.text(
            -36.5,
            y + 0.23,
            row["label"],
            fontsize=10.0,
            fontfamily="serif",
            color=color if role in ("sc_final", "is_final") else COLORS["text"],
            ha="left",
            va="bottom",
        )
        if role == "is_final":
            ax_test.text(
                row["hi"] + 1.4,
                y,
                f"{_fmt_pct1(row['abs_f4'])} ({_fmt_signed1(row['delta'])} pp, {_fmt_p(row['p'])})",
                fontsize=9.2,
                fontfamily="serif",
                color=color,
                va="center",
                ha="left",
                bbox={"facecolor": COLORS["bg"], "edgecolor": "none", "pad": 1.2},
                zorder=5,
            )
            ax_test.text(
                row["hi"] + 1.4,
                y - 0.24,
                "46% format errors, 31% context overflow",
                fontsize=8.4,
                fontfamily="serif",
                fontstyle="italic",
                color=COLORS["text_secondary"],
                va="top",
                ha="left",
                bbox={"facecolor": COLORS["bg"], "edgecolor": "none", "pad": 1.0},
                zorder=5,
            )
        else:
            # Anchor cleanly to the left of the reference line so zero text crosses x = 0.
            x_txt = min(row["lo"] - 1.4, -1.6)
            ax_test.text(
                x_txt,
                y,
                f"{_fmt_pct1(row['abs_f4'])} ({_fmt_signed1(row['delta'])} pp, {_fmt_p(row['p'])})",
                fontsize=9.2,
                fontfamily="serif",
                color=color,
                va="center",
                ha="right",
            )
            if role == "sc_final":
                ax_test.text(
                    -36.5,
                    y - 0.24,
                    "Full-recall pass at 4: 39.1% to 50.0% (McNemar p = 0.039)",
                    fontsize=8.3,
                    fontfamily="serif",
                    fontstyle="italic",
                    color=COLORS["blue"],
                    va="top",
                    ha="left",
                    bbox={"facecolor": COLORS["bg"], "edgecolor": "none", "pad": 1.0},
                    zorder=5,
                )

    ax_test.set_xlim(-37.0, 16.0)
    ax_test.set_ylim(-0.62, 2.74)
    ax_test.set_xticks((-30, -20, -10, 0, 10), ("-30", "-20", "-10", "0", "+10"))
    ax_test.set_yticks([])
    ax_test.set_xlabel(
        "Paired mean F4 change vs Base (percentage points)", fontsize=10.5, labelpad=6
    )
    range_frame(ax_test, (min(bounds), max(bounds)), show_left=False)

    add_source_note(
        fig,
        "Identical query schedule and seed across both arms; standard IS stopped at update 12 after collapse. "
        "Whiskers show 95% paired query bootstrap intervals (n = 64).",
        x=0.055,
        y=0.028,
    )
    save_figure(fig, str(out_path))


# ---------------------------------------------------------------------------
# Figure 2: Filing-aware tools & 128K-to-32K exact context-cap replay
# ---------------------------------------------------------------------------


def make_fig2(harness: dict[str, Any], replay: dict[str, Any], out_path: Path) -> None:
    fig = plt.figure(figsize=FIGSIZE)
    set_tufte_title(
        fig,
        "Filing-aware tools add 7.0 pp on dev (+1.9 pp on test), while 48K cap explains little",
        "Filing-aware vs basic tools (left) and exact replay of 128K trajectories at lower caps (right)",
        x=0.055,
        y_title=0.968,
        y_subtitle=0.908,
    )

    ax_h = fig.add_axes((0.165, 0.180, 0.335, 0.615))
    ax_r = fig.add_axes((0.590, 0.180, 0.370, 0.615))

    # Left panel: dumbbell comparison of basic vs filing-aware tools across overall + 3/5/7-fact strata
    ax_h.set_title("Development mean F4 by fact count (%)", loc="left", pad=10, fontsize=11.5)
    bm25_f4 = harness["bm25_top10_f4"]
    ax_h.axvline(bm25_f4, color=COLORS["muted"], linestyle=":", linewidth=1.0, zorder=1)
    ax_h.text(
        bm25_f4 + 1.2,
        1.48,
        f"Overall question-only\nBM25 top-10 ({_fmt_pct1(bm25_f4)})",
        fontsize=8.3,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="left",
        va="center",
    )

    strata = harness["strata"]
    ys = [3.0, 2.0, 1.0, 0.0]
    all_vals = [bm25_f4]
    for idx, (y, row) in enumerate(zip(ys, strata, strict=True)):
        v1, v2 = row["v1"], row["v2"]
        all_vals.extend((v1, v2))
        col = COLORS["blue"] if idx == 0 else COLORS["teal"]
        ax_h.plot(
            [v1, v2], [y, y], color=col, linewidth=2.2 if idx == 0 else 1.6, alpha=0.85, zorder=2
        )
        ax_h.plot(
            v1, y, marker="o", markersize=5.8, color=COLORS["default"], linestyle="none", zorder=4
        )
        ax_h.plot(v2, y, marker="D", markersize=6.0, color=col, linestyle="none", zorder=5)
        ax_h.text(
            v1 - 1.6,
            y,
            _fmt_pct1(v1),
            fontsize=8.8,
            fontfamily="serif",
            color=COLORS["default"],
            ha="right",
            va="center",
        )
        delta = v2 - v1
        ax_h.text(
            v2 + 1.8,
            y,
            f"{_fmt_pct1(v2)} ({_fmt_signed1(delta)} pp)",
            fontsize=8.9,
            fontfamily="serif",
            color=col,
            ha="left",
            va="center",
        )

    # Clean non-overlapping direct endpoint labels on the top dumbbell row
    ax_h.annotate(
        "Basic tools",
        xy=(strata[0]["v1"], 3.07),
        xytext=(strata[0]["v1"] - 7.5, 3.36),
        fontsize=9.0,
        fontfamily="serif",
        color=COLORS["default"],
        ha="right",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": COLORS["default"], "lw": 0.65},
    )
    ax_h.annotate(
        "Filing-aware tools",
        xy=(strata[0]["v2"], 3.07),
        xytext=(strata[0]["v2"] + 6.5, 3.36),
        fontsize=9.0,
        fontfamily="serif",
        color=COLORS["blue"],
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": COLORS["blue"], "lw": 0.65},
    )
    ax_h.text(
        14.0,
        2.50,
        f"Overall {_fmt_signed1(harness['overall_delta_pp'])} pp ({_fmt_p(harness['overall_p'])})\n"
        f"Empty curations: {_fmt_pct1(harness['v1_empty_pct'])} to "
        f"{_fmt_pct1(harness['v2_empty_pct'])} (p = 0.006)",
        fontsize=8.4,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["blue"],
        ha="left",
        va="center",
    )

    ax_h.set_xlim(6.0, 93.0)
    ax_h.set_ylim(-0.55, 3.72)
    ax_h.set_yticks(ys, [r["label"] for r in strata])
    ax_h.tick_params(axis="y", left=False, pad=6)
    ax_h.set_xticks((10, 30, 50, 70), ("10%", "30%", "50%", "70%"))
    ax_h.set_xlabel("Mean single-try F4 (%)", fontsize=10.5, labelpad=6)
    range_frame(ax_h, (min(10.0, min(all_vals)), max(70.0, max(all_vals))), show_left=False)

    # Right panel: exact 128K-to-32K context-cap replay curve (1K = 1,024 tokens)
    ax_r.set_title("Exact F4 under lower context caps (%)", loc="left", pad=10, fontsize=11.5)
    horizontal_light_grid(ax_r, (20, 30, 40, 50))
    caps_k = replay["caps_k"]
    dev_all = replay["dev_all_f4"]
    tr7 = replay["train7_f4"]
    dev7 = replay["dev7_f4"]

    ax_r.vlines(
        [49.152, 65.536],
        19.5,
        51.0,
        color=COLORS["muted"],
        linestyle=":",
        linewidth=1.0,
        zorder=1,
    )

    ax_r.plot(
        caps_k, dev_all, color=COLORS["blue"], marker="o", markersize=5.0, linewidth=2.0, zorder=4
    )
    ax_r.plot(
        caps_k,
        tr7,
        color=COLORS["orange"],
        linestyle="--",
        marker="s",
        markersize=4.6,
        linewidth=1.7,
        zorder=3,
    )
    ax_r.plot(
        caps_k,
        dev7,
        color=COLORS["default"],
        linestyle="-.",
        marker="^",
        markersize=4.6,
        linewidth=1.5,
        zorder=3,
    )

    direct_label(
        ax_r,
        caps_k[-1],
        dev_all[-1],
        f"All 64 dev queries\n{_fmt_pct1(dev_all[-1])}",
        color=COLORS["blue"],
        dx=6,
        dy=0,
        fontsize=8.6,
    )
    direct_label(
        ax_r,
        caps_k[-1],
        tr7[-1],
        f"7-fact train (46 queries)\n{_fmt_pct1(tr7[-1])}",
        color=COLORS["orange"],
        dx=6,
        dy=1,
        fontsize=8.6,
    )
    direct_label(
        ax_r,
        caps_k[-1],
        dev7[-1],
        f"7-fact dev (12 queries)\n{_fmt_pct1(dev7[-1])}",
        color=COLORS["default"],
        dx=6,
        dy=-2,
        fontsize=8.6,
    )

    # Well-separated callouts for 48K (49,152) and 64K losses, plus clear gap note.
    ax_r.annotate(
        f"48K (49,152) cap: {_fmt_signed1(-replay['dev_all_loss_49k'])} pp",
        xy=(49.152, dev_all[1]),
        xytext=(31.0, 53.2),
        fontsize=8.4,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["blue"],
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": COLORS["blue"], "lw": 0.65},
    )
    ax_r.annotate(
        f"64K cap: {_fmt_signed1(-replay['dev_all_loss_64k'])} pp",
        xy=(65.536, dev_all[2]),
        xytext=(100.0, 53.2),
        fontsize=8.4,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["blue"],
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": COLORS["blue"], "lw": 0.65},
    )
    ax_r.text(
        101.0,
        41.3,
        "55% to 63% of 7-fact evidence\nnever appears in any search\nresult even at 128K",
        fontsize=8.4,
        fontfamily="serif",
        fontstyle="italic",
        color=COLORS["text_secondary"],
        ha="center",
        va="center",
        bbox={"facecolor": COLORS["bg"], "edgecolor": "none", "pad": 2.2},
        zorder=5,
    )

    ax_r.set_xlim(27.0, 182.0)
    ax_r.set_ylim(17.5, 58.2)
    ax_r.set_xticks((32.768, 49.152, 65.536, 98.304, 131.072), ("32K", "48K", "64K", "96K", "128K"))
    ax_r.set_yticks((20, 30, 40, 50), ("20%", "30%", "40%", "50%"))
    ax_r.set_xlabel("Context cap (1K = 1,024 tokens)", fontsize=10.5, labelpad=6)
    range_frame(ax_r, (32.768, 131.072), (20.0, 50.0))

    add_source_note(
        fig,
        "Left: base GLM-5.4 on 64K setup (overall 43.76% to 50.75%, +6.99 pp). "
        "Right: exact replay of 128K (131,072-token) base trajectories on 256K setup (48K = 49,152 tokens).",
        x=0.055,
        y=0.028,
    )
    save_figure(fig, str(out_path))


# ---------------------------------------------------------------------------
# Figure 3: Blind test across setups & 8-try vs 4-try sharpening control
# ---------------------------------------------------------------------------


def make_fig3(arms: list[dict[str, Any]], out_path: Path) -> None:
    fig = plt.figure(figsize=FIGSIZE)
    set_tufte_title(
        fig,
        "Score-centered RL holds on blind test; short dev-selected runs do not",
        "Paired blind test changes vs 4-try base across serving setups and batch sizes (64 queries)",
        x=0.055,
        y_title=0.968,
        y_subtitle=0.908,
    )

    ax_m = fig.add_axes((0.305, 0.175, 0.310, 0.635))
    ax_b = fig.add_axes((0.660, 0.175, 0.310, 0.635))

    ax_m.set_title("Mean single-try F4 change (pp)", loc="left", pad=10, fontsize=11.5)
    ax_b.set_title("Best-of-N F4 change vs 4-try base (pp)", loc="left", pad=10, fontsize=11.5)

    for ax in (ax_m, ax_b):
        ax.vlines(0.0, -0.55, 5.42, color=COLORS["muted"], linestyle=":", linewidth=1.0, zorder=1)
        ax.text(
            0.0,
            5.50,
            "4-try base",
            fontsize=8.5,
            fontfamily="serif",
            fontstyle="italic",
            color=COLORS["text_secondary"],
            ha="center",
            va="bottom",
        )

    ys = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    all_bounds: list[float] = [0.0]

    for sep in (3.5, 0.5):
        ax_m.axhline(sep, color=COLORS["grid"], linewidth=0.75, zorder=0)
        ax_b.axhline(sep, color=COLORS["grid"], linewidth=0.75, zorder=0)

    for y, row in zip(ys, arms, strict=True):
        hl = row["highlight"]
        if hl == "sc":
            col, marker, ms, lw = COLORS["blue"], "o", 6.2, 1.9
        elif hl == "draw":
            col, marker, ms, lw = COLORS["teal"], "D", 5.8, 1.8
        elif hl == "muted":
            col, marker, ms, lw = COLORS["muted"], "s", 5.0, 1.1
        else:
            col, marker, ms, lw = COLORS["default"], "o", 5.2, 1.3

        # Mean F4 panel
        ax_m.hlines(y, row["mean_lo"], row["mean_hi"], color=col, linewidth=lw, zorder=3)
        ax_m.plot(
            row["mean_delta"],
            y,
            marker=marker,
            markersize=ms,
            markerfacecolor=COLORS["bg"] if hl == "muted" else col,
            markeredgecolor=col,
            markeredgewidth=1.2,
            linestyle="none",
            zorder=4,
        )
        all_bounds.extend((row["mean_lo"], row["mean_hi"]))
        m_txt = f"{_fmt_signed1(row['mean_delta'])} ({_fmt_p(row['mean_p'])})"
        ax_m.text(
            row["mean_hi"] + 0.8,
            y,
            m_txt,
            fontsize=8.5,
            fontfamily="serif",
            color=col,
            ha="left",
            va="center",
        )
        if row["note"]:
            ax_m.text(
                1.0,
                y - 0.30,
                row["note"],
                fontsize=7.9,
                fontfamily="serif",
                fontstyle="italic",
                color=COLORS["text_secondary"],
                ha="left",
                va="top",
            )

        # Best-of-N F4 panel: mute borderline SC u16 marker whose 95% CI crosses 0
        best_crosses_zero = row["best_lo"] <= 0.0 <= row["best_hi"]
        if hl == "draw":
            b_col, b_mfc, b_lw = COLORS["teal"], COLORS["teal"], 1.8
        elif hl == "sc" and best_crosses_zero:
            b_col, b_mfc, b_lw = COLORS["default"], COLORS["bg"], 1.3
        elif hl == "sc":
            b_col, b_mfc, b_lw = COLORS["blue"], COLORS["blue"], 1.9
        else:
            b_col = col
            b_mfc = COLORS["bg"] if hl == "muted" else col
            b_lw = lw

        ax_b.hlines(y, row["best_lo"], row["best_hi"], color=b_col, linewidth=b_lw, zorder=3)
        ax_b.plot(
            row["best_delta"],
            y,
            marker=marker,
            markersize=ms if not (hl == "sc" and best_crosses_zero) else 5.5,
            markerfacecolor=b_mfc,
            markeredgecolor=b_col,
            markeredgewidth=1.3,
            linestyle="none",
            zorder=4,
        )
        all_bounds.extend((row["best_lo"], row["best_hi"]))
        b_txt = f"{_fmt_signed1(row['best_delta'])} ({_fmt_p(row['best_p'])})"
        ax_b.text(
            row["best_hi"] + 0.8,
            y,
            b_txt,
            fontsize=8.5,
            fontfamily="serif",
            color=b_col,
            ha="left",
            va="center",
        )
        if hl == "sc" and best_crosses_zero:
            ax_b.text(
                row["best_hi"] + 0.8,
                y - 0.28,
                "CI crosses 0",
                fontsize=7.9,
                fontfamily="serif",
                fontstyle="italic",
                color=COLORS["text_secondary"],
                ha="left",
                va="top",
            )

    # Identical horizontal pp scale across both panels so equal deltas have equal lengths.
    shared_xlim = (-12.5, 29.0)
    shared_frame = (min(all_bounds), max(all_bounds))
    shared_ticks = (-10, -5, 0, 5, 10)
    shared_labels = ("-10", "-5", "0", "+5", "+10")

    ax_m.set_xlim(*shared_xlim)
    ax_m.set_ylim(-0.65, 5.75)
    ax_m.set_yticks(ys, [r["label"] for r in arms])
    ax_m.tick_params(axis="y", left=False, pad=8, labelsize=9.2)
    ax_m.set_xticks(shared_ticks, shared_labels)
    ax_m.set_xlabel("Paired mean F4 change (pp)", fontsize=10.5, labelpad=6)
    range_frame(ax_m, shared_frame, show_left=False)

    ax_b.set_xlim(*shared_xlim)
    ax_b.set_ylim(-0.65, 5.75)
    ax_b.set_yticks([])
    ax_b.set_xticks(shared_ticks, shared_labels)
    ax_b.set_xlabel("Paired best-of-N F4 change (pp)", fontsize=10.5, labelpad=6)
    range_frame(ax_b, shared_frame, show_left=False)

    add_source_note(
        fig,
        "Top two rows compare against 64K 4-try base (43.7% mean, 65.7% best-of-4); bottom four compare against 256K 4-try base "
        "(45.5% mean, 66.8% best-of-4). Whiskers show 95% paired query bootstrap intervals (n = 64).",
        x=0.055,
        y=0.028,
    )
    save_figure(fig, str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stability-dir",
        type=Path,
        default=None,
        help="Optional directory with stability evals/ and runs/ logs (raises if files are missing).",
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=None,
        help="Optional directory with truncation_dev64.json and truncation_train7.json replay reports.",
    )
    parser.add_argument(
        "--search-rl-dir",
        type=Path,
        default=None,
        help="Optional directory containing test64_statistics.json for the 256K large-batch sweep.",
    )
    parser.add_argument(
        "--harness-dir",
        type=Path,
        default=None,
        help="Optional directory containing dev_zero_analysis.json for the Harness V1/V2 comparison.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    apply_tufte_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1(
        _load_stability_data(args.stability_dir),
        args.out_dir / "fig1_score_centered_vs_is.png",
    )
    make_fig2(
        _load_harness_data(args.harness_dir),
        _load_replay_data(args.replay_dir, args.stability_dir),
        args.out_dir / "fig2_harness_v2_and_context_cap.png",
    )
    make_fig3(
        _load_test64_arms(args.stability_dir, args.search_rl_dir),
        args.out_dir / "fig3_search_rl_and_draw_budget.png",
    )


if __name__ == "__main__":
    main()
