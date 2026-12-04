"""Evaluation, strict double re-verification, and paired statistical reporting on test_64.

Supports:
  - `run`: evaluate a base model or Tinker sampler checkpoint under `p8`, `s4`, or `s8`
    (with `roofline` or `timing_only` feedback) and double-reverify every claimed win.
  - `compare`: compute paired bootstrap CIs, family-clustered sign-flip permutation p-values,
    and Holm-Bonferroni adjusted p-values across both full `test_64` and strictly `unseen_51`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from tinker import types

from tasks import HISTORICAL_EXPOSED_TEST_PIDS, frontier_tasks, load_split
from train import (
    CALL_TIMEOUT_S,
    cap_feedback,
    create_sampler,
    encode_chat,
    extend_prompt,
    extract_code,
    format_turn_feedback,
    make_verifier_fn,
    parse_response,
    task_prompt,
    tinker_session,
)
from verifier import FeedbackMode, confirmed_win, double_reverify, kernel_reward

ProtocolName = Literal["p8", "s4", "s4_timing_only", "s8"]


# ------------------------------------------------------------------ Paired statistics
def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def _sign_flip_p(diffs: np.ndarray, *, permutations: int, rng: np.random.Generator) -> float:
    if diffs.size == 0:
        return 1.0
    obs = abs(float(diffs.sum()))
    if obs == 0.0:
        return 1.0
    signs = rng.integers(0, 2, size=(permutations, diffs.size)) * 2 - 1
    null = np.abs(signs @ diffs)
    return float((np.count_nonzero(null >= obs - 1e-12) + 1) / (permutations + 1))


def paired_contrast(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    families: Mapping[str, str],
    *,
    resamples: int = 10_000,
    permutations: int = 20_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired b - a contrast with problem- and family-clustered bootstrap CIs & permutation p."""
    pids = sorted(set(scores_a) & set(scores_b))
    if not pids:
        raise ValueError("No overlapping problem IDs between runs")
    a_arr = np.array([float(scores_a[p]) for p in pids], dtype=np.float64)
    b_arr = np.array([float(scores_b[p]) for p in pids], dtype=np.float64)
    diffs = b_arr - a_arr
    rng = np.random.default_rng(seed)

    # Problem-level paired bootstrap 95% CI and sign-flip permutation p-value.
    boot_idx = rng.integers(0, len(pids), size=(resamples, len(pids)))
    boot_means = diffs[boot_idx].mean(axis=1)
    ci_prob = [float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))]
    p_perm = _sign_flip_p(diffs, permutations=permutations, rng=rng)

    # Family-clustered bootstrap 95% CI and sign-flip p-value (handles custom problem triplets).
    by_fam: dict[str, list[float]] = defaultdict(list)
    for pid, d in zip(pids, diffs, strict=True):
        by_fam[str(families.get(pid, pid))].append(float(d))
    fam_names = sorted(by_fam)
    fam_means = np.array([statistics.fmean(by_fam[f]) for f in fam_names], dtype=np.float64)
    fam_idx = rng.integers(0, len(fam_names), size=(resamples, len(fam_names)))
    fam_boot = fam_means[fam_idx].mean(axis=1)
    ci_fam = [float(np.quantile(fam_boot, 0.025)), float(np.quantile(fam_boot, 0.975))]
    p_fam = _sign_flip_p(fam_means, permutations=permutations, rng=rng)

    return {
        "n_problems": len(pids),
        "n_families": len(fam_names),
        "mean_a": float(a_arr.mean()),
        "mean_b": float(b_arr.mean()),
        "diff": float(diffs.mean()),
        "ci95": ci_prob,
        "ci95_family": ci_fam,
        "p_perm": p_perm,
        "p_family": p_fam,
        "n_better": int(np.count_nonzero(diffs > 1e-12)),
        "n_worse": int(np.count_nonzero(diffs < -1e-12)),
    }


def bundle_parallel_draws(episodes: Sequence[Mapping[str, Any]], k: int) -> dict[str, float]:
    """Group single-turn draws per problem into equal-budget bundles of size `k`."""
    by_pid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_pid[str(ep["pid"])].append(ep)
    out: dict[str, float] = {}
    for pid, eps in by_pid.items():
        ordered = sorted(eps, key=lambda e: int(e.get("traj", 0)))
        n_bundles = len(ordered) // k
        if n_bundles == 0:
            continue
        hits: list[float] = []
        for b in range(n_bundles):
            group = ordered[b * k : (b + 1) * k]
            hits.append(
                float(any(t.get("confirmed") for ep in group for t in (ep.get("turns") or [])))
            )
        out[pid] = statistics.fmean(hits)
    return out


def per_problem_metrics(
    episodes: Sequence[Mapping[str, Any]],
    *,
    unseen_only: bool = False,
) -> dict[str, dict[str, float]]:
    """Aggregate valid rate, confirmed episode success, and conservative reward per problem."""
    by_pid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for ep in episodes:
        pid = str(ep["pid"])
        if unseen_only and pid in HISTORICAL_EXPOSED_TEST_PIDS:
            continue
        by_pid[pid].append(ep)

    valid_ep: dict[str, float] = {}
    confirmed_ep: dict[str, float] = {}
    best_reward: dict[str, float] = {}
    conservative_reward: dict[str, float] = {}
    for pid, eps in by_pid.items():
        valid_ep[pid] = statistics.fmean(
            float(any(t.get("valid") for t in (e.get("turns") or []))) for e in eps
        )
        confirmed_ep[pid] = statistics.fmean(
            float(any(t.get("confirmed") for t in (e.get("turns") or []))) for e in eps
        )
        best_reward[pid] = statistics.fmean(
            max((float(t.get("reward", 0.0)) for t in (e.get("turns") or [])), default=0.0)
            for e in eps
        )
        # Audit fix: use minimum reward across original + 2 re-runs for claimed wins.
        conservative_reward[pid] = statistics.fmean(
            max(
                (float(t.get("min_reward", t.get("reward", 0.0))) for t in (e.get("turns") or [])),
                default=0.0,
            )
            for e in eps
        )
    return {
        "valid_ep": valid_ep,
        "confirmed_ep": confirmed_ep,
        "best_reward": best_reward,
        "conservative_reward": conservative_reward,
    }


def summarize_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute headline summary metrics for full `test_64` and strictly `unseen_51`."""
    all_turns = [t for ep in episodes for t in (ep.get("turns") or [])]
    claimed = sum(1 for t in all_turns if t.get("valid") and t.get("beats_compile"))
    confirmed = sum(1 for t in all_turns if t.get("confirmed"))
    all_m = per_problem_metrics(episodes, unseen_only=False)
    unseen_m = per_problem_metrics(episodes, unseen_only=True)
    return {
        "n_episodes": len(episodes),
        "n_problems": len(all_m["confirmed_ep"]),
        "claimed_wins": claimed,
        "confirmed_wins": confirmed,
        "all_64": {k: statistics.fmean(v.values()) if v else 0.0 for k, v in all_m.items()},
        "unseen_51": {k: statistics.fmean(v.values()) if v else 0.0 for k, v in unseen_m.items()},
    }


# ------------------------------------------------------------------ Evaluation runner
@dataclass
class EvalConfig:
    model: str
    base_url: str
    output_dir: str
    protocol: ProtocolName = "s4"
    sampler_path: str = ""
    tokenizer: str = ""
    dataset_dir: str = ""
    split: str = "test_64"
    gpu: str = "H100"
    feedback_mode: FeedbackMode = "roofline"
    n_traj: int = 3
    n_turns: int = 4
    turn1_tokens: int = 4096
    refine_tokens: int = 4096
    feedback_tokens: int = 768
    episode_ceiling: int = 49152
    reasoning_effort: str | None = "low"
    temperature: float = 1.0
    top_p: float = 1.0
    max_parallel: int = 32
    reverify_passes: int = 2
    verifier_cmd: str = ""


def reverify_episodes(
    episodes: list[dict[str, Any]],
    tasks_by_pid: Mapping[str, Mapping[str, Any]],
    verify_fn: Callable[[Mapping[str, Any], str], dict[str, Any]],
    *,
    reruns: int = 2,
    max_parallel: int = 16,
) -> list[dict[str, Any]]:
    """Run strict double independent re-verification on every claimed win in `episodes`."""
    todo: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (ep, turn)
        for ep in episodes
        for turn in (ep.get("turns") or [])
        if turn.get("valid") and turn.get("beats_compile") and turn.get("code")
    ]

    def _confirm_one(pair: tuple[dict[str, Any], dict[str, Any]]) -> None:
        ep, turn = pair
        orig = turn.get("result") or {
            "valid": turn["valid"],
            "beats_compile": turn["beats_compile"],
            "reward": turn["reward"],
            "gpu_family": ep.get("gpu"),
            "protocol": turn.get("protocol"),
            "verification_id": turn.get("verification_id"),
            "reward_speedup_vs_compile": turn.get("speedup_vs_compile"),
        }
        verdict = double_reverify(
            verify_fn,
            tasks_by_pid[str(ep["pid"])],
            str(turn["code"]),
            orig,
            reruns=reruns,
        )
        turn["confirmed"] = bool(verdict["confirmed"])
        turn["confirmed_speedup_vs_compile"] = verdict["speedup_vs_compile"]
        turn["min_reward"] = float(verdict["min_reward"])
        turn["reverify_reasons"] = verdict["reasons"]

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, min(len(todo), max_parallel))) as pool:
            list(pool.map(_confirm_one, todo))

    for ep in episodes:
        for turn in ep.get("turns") or []:
            turn.setdefault("confirmed", False)
            turn.setdefault("min_reward", float(turn.get("reward", 0.0)))
    return episodes


def evaluate_checkpoint(
    cfg: EvalConfig,
    *,
    api_key: str,
    verify_fn: Callable[[Mapping[str, Any], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run checkpoint evaluation + strict double re-verification and write JSONL artifacts."""
    from transformers import AutoTokenizer

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    tasks = load_split(cfg.split, cfg.dataset_dir) if cfg.dataset_dir else frontier_tasks()
    tasks_by_pid = {str(t["pid"]): t for t in tasks}
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer or cfg.model)
    if tok is None:
        raise RuntimeError(f"Could not load tokenizer from {cfg.tokenizer or cfg.model!r}")
    stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    verifier = verify_fn or make_verifier_fn(cfg.verifier_cmd or None)

    episodes: list[dict[str, Any]] = []
    lock = threading.Lock()
    ep_path = out_dir / "episodes.jsonl"

    with tinker_session(cfg.base_url, api_key) as service:
        sampler = create_sampler(
            service,
            base_model=None if cfg.sampler_path else cfg.model,
            model_path=cfg.sampler_path or None,
            stability="none",
        )

        def _one_episode(item: tuple[str, int]) -> dict[str, Any]:
            pid, traj = item
            task = tasks_by_pid[pid]
            prompt = encode_chat(
                tok,
                [{"role": "user", "content": task_prompt(task, cfg.gpu)}],
                reasoning_effort=cfg.reasoning_effort,
            )
            turns_out: list[dict[str, Any]] = []
            t_ep = time.time()
            for t in range(cfg.n_turns):
                max_new = cfg.turn1_tokens if t == 0 else cfg.refine_tokens
                if len(prompt) + max_new > cfg.episode_ceiling:
                    break
                params = types.SamplingParams(
                    max_tokens=max_new,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    stop=stop_ids or None,
                )
                resp = sampler.sample(types.ModelInput.from_ints(prompt), 1, params).result(
                    CALL_TIMEOUT_S
                )
                seq = resp.sequences[0]
                text = str(tok.decode(list(seq.tokens), skip_special_tokens=False))
                parsed = parse_response(text)
                truncated = "length" in str(seq.stop_reason).lower()
                code = (
                    extract_code(parsed.content)
                    if (parsed.thinking_complete and not truncated)
                    else None
                )
                complete_code = code is not None and not truncated
                res = verifier(task, code) if (complete_code and code is not None) else None
                infra = bool((res or {}).get("sandbox_error") or (res or {}).get("harness_error"))
                valid = bool((res or {}).get("valid")) and not infra
                beats = bool((res or {}).get("beats_compile")) and valid
                turns_out.append(
                    {
                        "turn": t + 1,
                        "completion_tokens": len(seq.tokens),
                        "truncated": truncated,
                        "valid": valid,
                        "beats_compile": beats,
                        "reward": 0.0 if infra else kernel_reward(res),
                        "speedup_vs_compile": (res or {}).get("reward_speedup_vs_compile"),
                        "verification_id": (res or {}).get("verification_id"),
                        "protocol": (res or {}).get("protocol"),
                        "result": res,
                        "code": code if valid else None,
                    }
                )
                if infra:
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
                    fb = cap_feedback(tok, fb, cfg.feedback_tokens)
                    prompt = extend_prompt(
                        tok,
                        prompt,
                        list(seq.tokens),
                        [{"role": "user", "content": fb}],
                        reasoning_effort=cfg.reasoning_effort,
                    )
            return {
                "pid": pid,
                "family": task.get("family"),
                "traj": traj,
                "gpu": cfg.gpu,
                "wall_s": round(time.time() - t_ep, 2),
                "turns": turns_out,
            }

        jobs = [(pid, k) for pid in tasks_by_pid for k in range(cfg.n_traj)]
        with ThreadPoolExecutor(max_workers=max(1, min(len(jobs), cfg.max_parallel))) as pool:
            futs = [pool.submit(_one_episode, j) for j in jobs]
            for fut in futs:
                try:
                    ep = fut.result()
                    with lock:
                        episodes.append(ep)
                except Exception:  # noqa: BLE001
                    print("EVAL_EPISODE_ERROR:\n" + traceback.format_exc()[-1500:], flush=True)

    if cfg.reverify_passes > 0:
        reverify_episodes(
            episodes,
            tasks_by_pid,
            verifier,
            reruns=cfg.reverify_passes,
            max_parallel=cfg.max_parallel,
        )

    with ep_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            slim_turns = [{k: v for k, v in t.items() if k != "result"} for t in ep["turns"]]
            fh.write(json.dumps({**ep, "turns": slim_turns}, default=str) + "\n")

    summary = summarize_episodes(episodes)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def compare_eval_files(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compare two `episodes.jsonl` files on full `test_64` and strictly `unseen_51`."""
    eps_a = [
        json.loads(line) for line in path_a.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    eps_b = [
        json.loads(line) for line in path_b.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    families = {str(e["pid"]): str(e.get("family", e["pid"])) for e in [*eps_a, *eps_b]}
    report: dict[str, Any] = {}
    for label, unseen_only in (("all_64", False), ("unseen_51", True)):
        ma = per_problem_metrics(eps_a, unseen_only=unseen_only)
        mb = per_problem_metrics(eps_b, unseen_only=unseen_only)
        metrics = ("valid_ep", "confirmed_ep", "best_reward", "conservative_reward")
        contrasts = {m: paired_contrast(ma[m], mb[m], families) for m in metrics}
        holm = holm_bonferroni([contrasts[m]["p_perm"] for m in metrics])
        for m, hp in zip(metrics, holm, strict=True):
            contrasts[m]["holm_p"] = hp
        report[label] = contrasts
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare GPU kernel RL checkpoints.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Evaluate a model or sampler checkpoint on test_64.")
    run_p.add_argument("--model", required=True)
    run_p.add_argument("--sampler-path", default="")
    run_p.add_argument("--tokenizer", default="")
    run_p.add_argument("--base-url", default=os.environ.get("TINKER_BASE_URL", ""))
    run_p.add_argument("--dataset-dir", default="")
    run_p.add_argument("--split", default="test_64")
    run_p.add_argument("--protocol", choices=("p8", "s4", "s4_timing_only", "s8"), default="s4")
    run_p.add_argument("--gpu", default="H100")
    run_p.add_argument("--output-dir", default="runs/eval")
    run_p.add_argument("--verifier-cmd", default="")
    run_p.add_argument("--max-parallel", type=int, default=32)
    run_p.add_argument("--reverify-passes", type=int, default=2)

    cmp_p = sub.add_parser("compare", help="Compare two episodes.jsonl files with paired tests.")
    cmp_p.add_argument("baseline_jsonl", type=Path)
    cmp_p.add_argument("candidate_jsonl", type=Path)

    args = parser.parse_args()
    if args.cmd == "compare":
        print(json.dumps(compare_eval_files(args.baseline_jsonl, args.candidate_jsonl), indent=2))
        return

    proto_defaults: dict[ProtocolName, tuple[int, int, FeedbackMode]] = {
        "p8": (8, 1, "roofline"),
        "s4": (3, 4, "roofline"),
        "s4_timing_only": (3, 4, "timing_only"),
        "s8": (2, 8, "roofline"),
    }
    n_traj, n_turns, fb_mode = proto_defaults[args.protocol]
    cfg = EvalConfig(
        model=args.model,
        sampler_path=args.sampler_path,
        tokenizer=args.tokenizer,
        base_url=args.base_url,
        output_dir=args.output_dir,
        protocol=args.protocol,
        dataset_dir=args.dataset_dir,
        split=args.split,
        gpu=args.gpu,
        feedback_mode=fb_mode,
        n_traj=n_traj,
        n_turns=n_turns,
        max_parallel=args.max_parallel,
        reverify_passes=args.reverify_passes,
        verifier_cmd=args.verifier_cmd,
    )
    summary = evaluate_checkpoint(cfg, api_key=os.environ.get("TINKER_API_KEY", ""))
    print(json.dumps(summary, indent=2))


# Re-export confirmed_win for convenience when importing eval helpers.
__all__ = [
    "EvalConfig",
    "bundle_parallel_draws",
    "compare_eval_files",
    "confirmed_win",
    "evaluate_checkpoint",
    "holm_bonferroni",
    "paired_contrast",
    "per_problem_metrics",
    "reverify_episodes",
    "summarize_episodes",
]

if __name__ == "__main__":
    main()
