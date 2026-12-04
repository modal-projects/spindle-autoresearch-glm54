"""Forgetting scores, physical-layer routing overlap and shared-factor norms."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

TIERS = ("tier1", "tier2", "tier3", "tier4", "tier5")
TIER_LABELS = dict(
    zip(
        TIERS,
        ("same prefix", "same domain", "sister domain", "Python", "arXiv"),
        strict=True,
    )
)
PHYSICAL_LAYERS = range(3, 78)
EXPERTS = 256
Array = NDArray[np.integer | np.floating]
Scores = dict[str, Array]


class TierScore(TypedDict):
    label: str
    forgotten_bits: float
    baseline_bits: float
    fractional_forgetting: float
    F_over_L: float | None


class ForgettingScore(TypedDict):
    memorized_fraction: float
    learned_bits: float
    tiers: dict[str, TierScore]


class CheckpointScore(ForgettingScore):
    step: int


def forgetting_scores(baseline: Scores, current: Scores) -> ForgettingScore:
    """Compare paired sequence NLLs in nats, pooling the baseline bits within each tier."""
    for name in ("train", *TIERS):
        before, after = baseline[name], current[name]
        if before.ndim != 1 or before.shape != after.shape or before.size == 0:
            raise ValueError(f"{name} requires aligned, nonempty scores")
        if not (
            np.isfinite(before).all() and np.isfinite(after).all() and before.sum() > 0
        ):
            raise ValueError(f"{name} requires finite scores and positive baseline NLL")
    train_base = float(baseline["train"].sum())
    learned = train_base - float(current["train"].sum())
    fraction = learned / train_base
    tiers: dict[str, TierScore] = {}
    for name in TIERS:
        base = float(baseline[name].sum())
        delta = float((current[name] - baseline[name]).sum())
        tiers[name] = {
            "label": TIER_LABELS[name],
            "forgotten_bits": delta / math.log(2),
            "baseline_bits": base / math.log(2),
            "fractional_forgetting": delta / base,
            "F_over_L": delta / base / fraction if fraction > 0 else None,
        }
    return {
        "memorized_fraction": fraction,
        "learned_bits": learned / math.log(2),
        "tiers": tiers,
    }


def physical_counts(counts: Array) -> NDArray[np.int64]:
    """Pool the two executions of layers 26–53 before normalizing histograms."""
    if (
        counts.ndim < 2
        or counts.shape[-2:] != (103, EXPERTS)
        or counts.dtype.kind not in "iu"
    ):
        raise ValueError("expected integer counts with trailing shape (103, 256)")
    if np.any(counts < 0):
        raise ValueError("expert counts must be nonnegative")
    counts = counts.astype(np.int64, copy=False)
    return np.concatenate(
        (
            counts[..., :23, :],
            counts[..., 23:51, :] + counts[..., 51:79, :],
            counts[..., 79:, :],
        ),
        axis=-2,
    )


def route_counts(routed_experts: Array) -> NDArray[np.int64]:
    """Count top-eight IDs from an aligned [input token, layer, expert slot] capture."""
    if routed_experts.ndim != 3 or routed_experts.shape[1:] not in ((103, 8), (106, 8)):
        raise ValueError("expected [tokens, 103 sparse or 106 total slots, 8]")
    routes = routed_experts[:, -103:, :].astype(np.int64)
    if routed_experts.dtype.kind not in "iu" or np.any(
        (routes < 0) | (routes >= EXPERTS)
    ):
        raise ValueError("expert IDs must be integers in [0, 256)")
    if np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0):
        raise ValueError("duplicate experts in a top-eight route")
    offsets = EXPERTS * np.arange(103)[None, :, None]
    return np.bincount((routes + offsets).ravel(), minlength=103 * EXPERTS).reshape(
        103, EXPERTS
    )


def corpus_route_counts(corpus: Path, routes: Path, bits: int) -> None:
    """Read one teacher-forced capture batch per split and persist aligned counts."""
    for split in (f"train-{bits}", *TIERS):
        rows = json.loads((corpus / f"{split}.json").read_text())["rows"]
        with np.load(routes / f"{split}.npz") as data:
            captured, offsets = data["routed_experts"], data["offsets"]
        lengths = [len(row["prefix"]) + len(row["completion"]) - 1 for row in rows]
        if not np.array_equal(offsets, np.cumsum([0, *lengths])) or len(
            captured
        ) != sum(lengths):
            raise ValueError(f"{split} routing capture does not align with corpus rows")
        counts = np.stack(
            [
                route_counts(
                    captured[offsets[i] + len(row["prefix"]) - 1 : offsets[i + 1]]
                )
                for i, row in enumerate(rows)
            ]
        )
        if split.startswith("train-"):
            counts = counts.sum(axis=0)
        np.savez_compressed(corpus / f"{split}.npz", counts=counts)


def weighted_overlap(train: Array, probes: Array) -> NDArray[np.float64]:
    """Return one weighted Jaccard score per probe, averaged over physical layers."""
    if train.ndim != 2 or probes.ndim != 3:
        raise ValueError(
            "expected one training histogram and a batch of probe histograms"
        )
    train, probes = physical_counts(train), physical_counts(probes)
    train_total = train.sum(axis=-1, keepdims=True)
    probe_total = probes.sum(axis=-1, keepdims=True)
    if np.any(train_total == 0) or np.any(probe_total == 0):
        raise ValueError("every physical layer needs at least one assignment")
    p, q = train / train_total, probes / probe_total
    return (np.minimum(p, q).sum(axis=-1) / np.maximum(p, q).sum(axis=-1)).mean(axis=-1)


def shared_factor_norm(
    a: Array, b: Array, alpha: float
) -> tuple[NDArray[np.float64], float]:
    """Measured and Kaiming-predicted Frobenius norms of (alpha/rank) B @ A."""
    if (
        a.ndim not in (2, 3)
        or b.ndim != 2
        or not b.shape[1]
        or a.shape[-2] != b.shape[1]
    ):
        raise ValueError("expected A[..., rank, input] and B[output, rank]")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    a, b = a.astype(np.float64), b.astype(np.float64)
    gram_a = a @ a.swapaxes(-1, -2)
    gram_b = b.T @ b
    scale = alpha / b.shape[1]
    measured = scale * np.sqrt(
        np.maximum(0, np.einsum("...ij,ij->...", gram_a, gram_b))
    )
    predicted = scale * float(np.linalg.norm(b)) / math.sqrt(3)
    return np.asarray(measured), predicted


FACTOR_KEY = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\."
    r"(w[123]|gate_proj|up_proj|down_proj)\.lora_([AB])(?:\.weight)?$"
)
PROJECTION = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
FACTORS = {"w2_A", "w2_B", "w1_B", "w3_B"}


def mapped_factors(directory: Path) -> tuple[int, float, dict[tuple[int, str], Array]]:
    """Map the routed PEFT tensor slices without reading the full adapter into memory."""
    config = json.loads((directory / "adapter_config.json").read_text())
    rank, alpha = int(config["r"]), float(config["lora_alpha"])
    result = {}
    for path in sorted(directory.glob("adapter_model*.safetensors")):
        with path.open("rb") as file:
            (size,) = struct.unpack("<Q", file.read(8))
            if not 0 < size <= min(100_000_000, path.stat().st_size - 8):
                raise ValueError(f"invalid safetensors header in {path}")
            entries = json.loads(file.read(size))
        for name, entry in entries.items():
            match = FACTOR_KEY.search(name)
            if not match:
                continue
            layer, proj, side = match.groups()
            factor = f"{PROJECTION.get(proj, proj)}_{side}"
            if factor not in FACTORS:
                continue
            key = (int(layer), factor)
            if key in result:
                raise ValueError(f"duplicate checkpoint tensor {name}")
            dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[entry["dtype"]]
            result[key] = np.memmap(
                path,
                dtype=dtype,
                mode="r",
                offset=8 + size + entry["data_offsets"][0],
                shape=tuple(entry["shape"]),
            )
    expected = {(layer, factor) for layer in PHYSICAL_LAYERS for factor in FACTORS}
    if result.keys() != expected:
        raise ValueError(
            "expected four routed adapter factors in every physical MoE layer"
        )
    return rank, alpha, result


def float_factor(value: Array) -> NDArray[np.float32]:
    if value.dtype.kind == "u":
        return (value.astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32, copy=False)


def checkpoint_norms(
    initial: Path, updated: Path, counts: Array | None = None
) -> dict[str, object]:
    rank, alpha, before = mapped_factors(initial)
    other_rank, other_alpha, after = mapped_factors(updated)
    if (rank, alpha) != (other_rank, other_alpha):
        raise ValueError("adapter rank and alpha changed")
    hits = physical_counts(counts) if counts is not None else None
    if hits is not None and hits.shape != (75, EXPERTS):
        raise ValueError("expected one histogram for the update being measured")
    ratios = []
    for position, layer in enumerate(PHYSICAL_LAYERS):
        if any(
            np.any(float_factor(before[layer, factor]))
            for factor in ("w1_B", "w2_B", "w3_B")
        ):
            raise ValueError("initial B factors must be zero")
        a, initial_a = after[layer, "w2_A"], before[layer, "w2_A"]
        gate, up = after[layer, "w1_B"], after[layer, "w3_B"]
        if a.shape[:2] != (EXPERTS, rank) or a.ndim != 3 or a.shape != initial_a.shape:
            raise ValueError("expected an input factor per expert")
        if any(
            v.ndim != 3 or v.shape[0] != EXPERTS or v.shape[2] != rank
            for v in (gate, up)
        ):
            raise ValueError("expected one gate and up output factor per expert")
        b = after[layer, "w2_B"]
        if b.ndim == 3 and b.shape[0] in (1, EXPERTS):
            if any(not np.array_equal(copy, b[0]) for copy in b[1:]):
                raise ValueError(
                    f"down-projection B differs across experts in layer {layer}"
                )
            b = b[0]
        b = float_factor(b)
        if not np.any(b):
            continue
        for start in range(0, EXPERTS, 32):
            block = slice(start, start + 32)
            keep = (a[block] == initial_a[block]).all(axis=(1, 2))
            keep &= ~(
                float_factor(gate[block]).any(axis=(1, 2))
                | float_factor(up[block]).any(axis=(1, 2))
            )
            if hits is not None:
                keep &= hits[position, block] == 0
            if np.any(keep):
                actual, prediction = shared_factor_norm(
                    float_factor(a[block][keep]), b, alpha
                )
                ratios.extend((actual / prediction).tolist())
    if not ratios:
        raise ValueError("no untouched experts with a nonzero shared down-projection B")
    rms = float(np.sqrt(np.mean(np.square(ratios))))
    return {
        "expert_layer_pairs": len(ratios),
        "rms_ratio": rms,
        "cv": float(np.std(ratios) / np.mean(ratios)),
    }


def score_history(
    directory: Path, target: float
) -> tuple[Scores, Scores | None, list[CheckpointScore]]:
    files = sorted(
        directory.glob("scores-*.npz"), key=lambda path: int(path.stem.split("-")[1])
    )
    if not files or int(files[0].stem.split("-")[1]) != 0:
        raise ValueError(f"{directory} has no update-zero scores")
    history: list[CheckpointScore] = []
    matched, previous, baseline = None, None, None
    for file in files:
        with np.load(file) as saved:
            scores = {name: saved[name] for name in ("train", *TIERS)}
        if baseline is None:
            baseline = scores
        point = forgetting_scores(baseline, scores)
        fraction = float(point["memorized_fraction"])
        if (
            previous is not None
            and matched is None
            and previous[0] < target <= fraction
        ):
            mix = (target - previous[0]) / (fraction - previous[0])
            matched = {
                name: old + mix * (scores[name] - old)
                for name, old in previous[1].items()
            }
        previous = (fraction, scores)
        history.append({"step": int(file.stem.split("-")[1]), **point})
    assert baseline is not None
    return baseline, matched, history


def line_fit(x: Array, y: Array) -> dict[str, float | None]:
    x, y = np.asarray(x), np.asarray(y)
    design = np.column_stack((np.ones(x.size), x))
    coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 2:
        raise ValueError("overlap has no variation")
    intercept, slope = map(float, coeff)
    tss = float(np.square(y - y.mean()).sum())
    return {
        "intercept": intercept,
        "slope": slope,
        "zero_to_full_ratio": intercept / (intercept + slope)
        if slope > 0 and intercept + slope > 0
        else None,
        "r2": 1 - float(np.square(y - design @ coeff).sum()) / tss if tss else None,
    }


def study_report(directories: list[Path], target: float) -> dict[str, object]:
    runs, design, outcome = [], [], []
    configs = [json.loads((path / "config.json").read_text()) for path in directories]
    seeds = sorted({cfg["seed"] for cfg in configs})
    for path, cfg in zip(directories, configs, strict=True):
        baseline, matched, history = score_history(path, target)
        point = forgetting_scores(baseline, matched) if matched is not None else None
        differences = []
        last = history[-1]["step"]
        for entry in history:
            fiction = entry["tiers"]["tier2"]["F_over_L"]
            python = entry["tiers"]["tier4"]["F_over_L"]
            if (
                entry["step"] >= last - 100
                and fiction is not None
                and python is not None
            ):
                differences.append(python - fiction)
        runs.append(
            {
                "run": str(path),
                "matched": point,
                "last_update": last,
                "last_100_python_minus_fiction": float(np.mean(differences))
                if differences
                else None,
            }
        )
        fiction = point["tiers"]["tier2"]["F_over_L"] if point is not None else None
        if fiction is not None and fiction > 0:
            design.append(
                [
                    1.0,
                    math.log(cfg["lr"]),
                    math.log(cfg["rank"]),
                    *(float(cfg["seed"] == seed) for seed in seeds[1:]),
                ]
            )
            outcome.append(math.log(fiction))
    result: dict[str, object] = {"fraction": target, "runs": runs}
    if directories and len({cfg["bits"] for cfg in configs}) != 1:
        raise ValueError("fit one corpus size at a time")
    if design and len(design) > len(design[0]):
        matrix = np.asarray(design)
        beta, ss, rank, _ = np.linalg.lstsq(matrix, outcome, rcond=None)
        if rank == matrix.shape[1]:
            covariance = (
                float(ss[0]) / (len(matrix) - rank) * np.linalg.pinv(matrix.T @ matrix)
            )
            errors = np.sqrt(np.diag(covariance))
            result["fiction_elasticities"] = {
                "lr": float(beta[1]),
                "lr_se": float(errors[1]),
                "rank": float(beta[2]),
                "rank_se": float(errors[2]),
                "runs": len(matrix),
            }
    return result


def overlap_report(
    corpus: Path, bits: int, run: Path, target: float
) -> dict[str, object]:
    baseline, matched, _ = score_history(run, target)
    if matched is None:
        raise ValueError("this run did not reach the requested memorized fraction")
    with np.load(corpus / f"train-{bits}.npz") as saved:
        train = saved["counts"]
    x, y = [], []
    for tier in TIERS:
        with np.load(corpus / f"{tier}.npz") as saved:
            x.append(weighted_overlap(train, saved["counts"]))
        y.append((matched[tier] - baseline[tier]) / baseline[tier])
        if x[-1].shape != y[-1].shape:
            raise ValueError(f"{tier} routing rows do not align with scores")
    tier_x = np.array([a.mean() for a in x])
    tier_y = np.array(
        [float((matched[t] - baseline[t]).sum() / baseline[t].sum()) for t in TIERS]
    )
    centered_x = np.concatenate([a - a.mean() for a in x])
    centered_y = np.concatenate([a - a.mean() for a in y])
    within_tier = line_fit(centered_x, centered_y)
    return {
        "tiers": dict(
            zip(TIERS, zip(tier_x.tolist(), tier_y.tolist(), strict=True), strict=True)
        ),
        "per_probe": line_fit(np.concatenate(x), np.concatenate(y)),
        "five_tier_means": line_fit(tier_x, tier_y),
        "within_tier": {"slope": within_tier["slope"], "partial_r2": within_tier["r2"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summarize = commands.add_parser("summarize")
    summarize.add_argument("runs", nargs="+", type=Path)
    summarize.add_argument("--fraction", type=float, default=0.985)
    route = commands.add_parser("counts")
    route.add_argument("--corpus", required=True, type=Path)
    route.add_argument("--routes", required=True, type=Path)
    route.add_argument("--bits", type=int, default=65536)
    overlap = commands.add_parser("overlap")
    overlap.add_argument("--corpus", required=True, type=Path)
    overlap.add_argument("--run", required=True, type=Path)
    overlap.add_argument("--bits", type=int, default=65536)
    overlap.add_argument("--fraction", type=float, default=0.985)
    norm = commands.add_parser("checkpoint")
    norm.add_argument("--initial", required=True, type=Path)
    norm.add_argument("--updated", required=True, type=Path)
    norm.add_argument("--route-counts", type=Path)
    args = parser.parse_args()
    if args.command == "counts":
        corpus_route_counts(args.corpus, args.routes, args.bits)
        return
    if args.command == "summarize":
        result = study_report(args.runs, args.fraction)
    elif args.command == "overlap":
        result = overlap_report(args.corpus, args.bits, args.run, args.fraction)
    elif args.route_counts:
        with np.load(args.route_counts) as saved:
            result = checkpoint_norms(args.initial, args.updated, saved["counts"])
    else:
        result = checkpoint_norms(args.initial, args.updated)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
