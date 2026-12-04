"""Score-centered GRPO for a notes-memory reader on a Tinker or Spindle server.

    python train.py --model MODEL --ws data/ws/bcp-train-0{0..8} --variants clean --out runs/armB
    modal run --detach train.py --args "--model MODEL --ws /data/ws/bcp-train-0{0..8} ..."

One update: draw 3-question sessions, roll out a group of episodes per session, score each episode
with a conditional efficiency reward, drop groups with no learning signal (DAPO active sampling),
pack every multi-turn episode into one datum, and take one optimizer step.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import os
import random
import shlex
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import tinker
from numpy.typing import ArrayLike
from tinker import types
from transformers import PreTrainedTokenizerBase

from agent import RolloutConfig, Sampler, Turn, ready, run_bounded, run_session, tinker_sampler
from eval import summarize
from workspace import Workspace

try:
    import modal
except ImportError:  # Modal is optional; `python train.py` runs anywhere.
    modal = None

TOKEN_SCALE = 32_768
MIN_EFFICIENCY = 0.25
MAX_CHUNK_TOKENS = 49_152
MAX_CHUNK_DATUMS = 8


@dataclass(frozen=True)
class TrainConfig:
    """Defaults are the recipe of the reported runs."""

    model: str
    ws: list[Path]
    variants: list[str]
    out: Path
    steps: int = 24
    groups: int = 8  # active groups per update
    group_size: int = 8  # episodes per session
    lam: float = 0.30  # token cost weight in the efficiency term
    decoy_penalty: float = 0.75  # per unit fraction of questions answered with an unverified decoy
    min_reward_spread: float = 0.02  # groups with a smaller reward range carry no signal
    refill_rounds: int = 1
    max_attempted_groups_mult: float = 2.0
    lr: float = 1e-4
    grad_clip_norm: float = 1.0
    rank: int = 32
    seed: int = 42
    ref_gen_tokens: int = 4_096  # Dr. GRPO denominator: groups * group_size * ref_gen_tokens
    loss: str = "score_centered"  # or "importance_sampling" on servers without sampler replay
    concurrency: int = 16  # episodes in flight
    save_state_every: int = 4
    rollout: RolloutConfig = field(
        default_factory=lambda: RolloutConfig(max_turns=24, turn_max_tokens=2_560)
    )


# ---------------------------------------------------------------------------------------------
# Reward, groups and packing
# ---------------------------------------------------------------------------------------------


def reward(
    part_acc: float,
    total_tokens: int,
    lam: float,
    unverified_decoy_frac: float = 0.0,
    decoy_penalty: float = 0.75,
) -> float:
    """acc * max(0.25, 1 - lam * T / 32K) - decoy_penalty * unverified_decoy_frac.

    Tokens only discount a correct answer, so a wrong answer cannot win by being short. The floor
    keeps long correct episodes better than short wrong ones. The penalty makes copying a stale
    note without opening its raw source worse than spending tokens to check it.
    """
    efficiency = max(MIN_EFFICIENCY, 1.0 - lam * total_tokens / TOKEN_SCALE)
    return part_acc * efficiency - decoy_penalty * unverified_decoy_frac


def group_status(rewards: Sequence[float], accs: Sequence[float], min_spread: float) -> str:
    """'active' when the group can teach something; otherwise why it is dropped."""
    if all(a <= 0 for a in accs):
        return "all_wrong"
    if max(rewards) - min(rewards) < min_spread:
        return "all_right" if all(a >= 1 for a in accs) else "constant"
    return "active"


def group_advantages(rewards: Sequence[float]) -> list[float]:
    """Dr. GRPO: center on the group mean, no division by the standard deviation."""
    mean = statistics.mean(rewards)
    return [r - mean for r in rewards]


def _tensor(values: ArrayLike, dtype: type[np.generic]) -> types.TensorData:
    return types.TensorData.from_numpy(np.asarray(values, dtype=dtype))


def pack_trajectory(turns: Sequence[Turn], advantage: float, denominator: int) -> types.Datum:
    """Pack a whole multi-turn episode into one datum.

    Every prompt must extend the previous prompt and completion token for token, so the episode is
    a single sequence: completions are trained, prompts and tool results are context. Advantages
    are divided by a denominator fixed for the whole update (Dr. GRPO), not by this episode's
    length. When the turns carry sampler supports, they are laid out per target for score_centered.
    """
    tokens: list[int] = []
    sampled = np.zeros(0, dtype=bool)
    logprobs: list[float] = []
    supports = all(t.completion.support is not None for t in turns)
    ids: list[int] = []
    support_logprobs: list[float] = []
    row_sizes: list[int] = []
    for turn in turns:
        prompt, c = turn.prompt, turn.completion
        if len(prompt) <= len(tokens) or prompt[: len(tokens)] != tokens:
            raise ValueError("Each prompt must extend the previous prompt and completion")
        new_context = len(prompt) - len(tokens)
        tokens += prompt[len(tokens) :] + c.tokens
        sampled = np.concatenate(
            [sampled, np.zeros(new_context, bool), np.ones(len(c.tokens), bool)]
        )
        logprobs += [0.0] * new_context + c.logprobs
        row_sizes += [0] * new_context
        if supports:
            offsets = c.support.offsets
            if len(offsets) != len(c.tokens) + 1:
                raise ValueError("Sampler support does not match the completion")
            ids += c.support.ids
            support_logprobs += c.support.logprobs
            row_sizes += [b - a for a, b in itertools.pairwise(offsets)]
    target = sampled[1:]  # target i predicts token i + 1
    inputs: dict[str, types.TensorData] = {
        "target_tokens": _tensor(tokens[1:], np.int64),
        "weights": _tensor(target, np.float32),
        "logprobs": _tensor(logprobs[1:], np.float32),
        "advantages": _tensor(target * (advantage / denominator), np.float32),
    }
    if supports:
        inputs["sampling_mask_ids"] = _tensor(ids, np.int64)
        inputs["sampling_mask_offsets"] = _tensor(
            np.concatenate([[0], np.cumsum(row_sizes[1:])]), np.int64
        )
        inputs["sampling_mask_logprobs"] = _tensor(support_logprobs, np.float32)
    return types.Datum(model_input=types.ModelInput.from_ints(tokens[:-1]), loss_fn_inputs=inputs)


def chunks(datums: Sequence[types.Datum]) -> list[list[types.Datum]]:
    """Forward-backward requests of at most MAX_CHUNK_TOKENS tokens and MAX_CHUNK_DATUMS datums."""
    out: list[list[types.Datum]] = []
    used = 0
    for d in datums:
        if (
            not out
            or used + d.model_input.length > MAX_CHUNK_TOKENS
            or len(out[-1]) >= MAX_CHUNK_DATUMS
        ):
            out.append([])
            used = 0
        out[-1].append(d)
        used += d.model_input.length
    return out


def sample_train_kl(
    datums: Sequence[types.Datum], outputs: Sequence[dict[str, Any]]
) -> float | None:
    """Mean 0.5 * (trainer - sampler logprob)^2 over trained tokens: how far the two engines drift."""
    diffs = []
    for d, out in zip(datums, outputs, strict=True):
        keep = d.loss_fn_inputs["weights"].to_numpy() > 0
        diffs.append(
            out["logprobs"].to_numpy()[keep] - d.loss_fn_inputs["logprobs"].to_numpy()[keep]
        )
    flat = np.concatenate(diffs) if diffs else np.zeros(0)
    return float(np.mean(0.5 * flat**2)) if flat.size else None


# ---------------------------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------------------------


class SessionStream:
    """Deterministic stream of (workspace, variant, session) slots.

    Slot i maps to the same workspace and questions for any variant list, so runs that train on
    different notes variants see the same questions in the same order.
    """

    def __init__(self, workspaces: Sequence[Workspace], variants: Sequence[str], seed: int) -> None:
        self.workspaces, self.variants, self.seed = list(workspaces), list(variants), seed
        self.cursor, self._epoch = 0, 0
        self._buffer: list[tuple[Workspace, tuple[str, ...]]] = []

    def take(self, n: int) -> list[tuple[Workspace, str, tuple[str, ...]]]:
        out = []
        for _ in range(n):
            if not self._buffer:
                batch = [
                    (ws, s)
                    for ws in self.workspaces
                    for s in ws.sessions(seed=f"{self.seed}:{self._epoch}")
                ]
                random.Random(f"{self.seed}:order:{self._epoch}").shuffle(batch)
                self._buffer, self._epoch = batch, self._epoch + 1
            ws, qids = self._buffer.pop(0)
            out.append(
                (
                    ws,
                    random.Random(f"{self.seed}:variant:{self.cursor}").choice(self.variants),
                    qids,
                )
            )
            self.cursor += 1
        return out

    def advance_to(self, cursor: int) -> None:
        while self.cursor < cursor:
            self.take(1)


async def collect(
    cfg: TrainConfig,
    stream: SessionStream,
    sample: Sampler,
    tokenizer: PreTrainedTokenizerBase,
    denominator: int,
) -> tuple[list[types.Datum], list[dict[str, Any]], Counter[str]]:
    """Roll out groups until `cfg.groups` are active or the attempt budget runs out."""
    datums: list[types.Datum] = []
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    budget = math.ceil(cfg.groups * cfg.max_attempted_groups_mult)
    for round_ in range(cfg.refill_rounds + 1):
        shortfall = cfg.groups - counts["active"]
        if shortfall <= 0 or counts["attempted"] >= budget:
            break
        rate = max(0.35, counts["active"] / counts["attempted"]) if round_ else 1.0
        sessions = stream.take(
            min(budget - counts["attempted"], cfg.groups, math.ceil(shortfall / rate))
        )
        jobs = [
            partial(run_session, sample, tokenizer, ws, variant, qids, cfg.rollout, sample_index=k)
            for ws, variant, qids in sessions
            for k in range(cfg.group_size)
        ]
        results = await run_bounded(jobs, cfg.concurrency)
        for i in range(len(sessions)):
            draws = results[i * cfg.group_size : (i + 1) * cfg.group_size]
            counts["attempted"] += 1
            if any(isinstance(d, BaseException) for d in draws):
                status = "infra_failure"
            else:
                diags = [row["diag"] for row, _ in draws]
                rewards = [
                    reward(
                        d["part_acc"],
                        row["total_tokens"],
                        cfg.lam,
                        d["unverified_decoy_frac"],
                        cfg.decoy_penalty,
                    )
                    for d, (row, _) in zip(diags, draws, strict=True)
                ]
                status = group_status(
                    rewards, [d["part_acc"] for d in diags], cfg.min_reward_spread
                )
                if status == "active" and counts["active"] >= cfg.groups:
                    status = "unused"
                if status == "active":
                    try:
                        datums += [
                            pack_trajectory(turns, adv, denominator)
                            for (_, turns), adv in zip(
                                draws, group_advantages(rewards), strict=True
                            )
                        ]
                    except ValueError:
                        status = "pack_failure"
                for (row, _), r in zip(draws, rewards, strict=True):
                    rows.append({**row, "reward": r, "group_status": status})
            counts[status] += 1
    return datums, rows, counts


def _check_train_split(workspaces: Sequence[Workspace]) -> None:
    if bad := [ws.ws_id for ws in workspaces if ws.spec["split"] != "train"]:
        raise ValueError(f"refusing to train on non-train workspaces: {bad}")


async def train(
    cfg: TrainConfig, base_url: str | None = None, on_step: Callable[[], object] | None = None
) -> dict[str, Any]:
    workspaces = [Workspace(p) for p in cfg.ws]
    _check_train_split(workspaces)
    cfg.out.mkdir(parents=True, exist_ok=True)
    progress_path = cfg.out / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"steps": []}
    stream = SessionStream(workspaces, cfg.variants, cfg.seed)
    service = tinker.ServiceClient(base_url=base_url)
    saved = [s for s in progress["steps"] if s.get("state_path")]
    if saved:
        trainer = ready(
            service.create_training_client_from_state_with_optimizer(saved[-1]["state_path"])
        )
        start, sampler_path = saved[-1]["step"], saved[-1]["sampler_path"]
        stream.advance_to(saved[-1]["cursor"])
        progress["steps"] = [s for s in progress["steps"] if s["step"] <= start]
    else:
        trainer = ready(
            service.create_lora_training_client(
                base_model=cfg.model,
                rank=cfg.rank,
                seed=cfg.seed,
                train_attn=True,
                train_mlp=True,
                train_unembed=False,
            )
        )
        start, sampler_path = (
            0,
            trainer.save_weights_for_sampler(f"{cfg.out.name}-s0").result().path,
        )
    tokenizer = trainer.get_tokenizer()
    denominator = cfg.groups * cfg.group_size * cfg.ref_gen_tokens
    loss_config = (
        {"sampling_temperature": cfg.rollout.temperature} if cfg.loss == "score_centered" else None
    )

    for step in range(start + 1, cfg.steps + 1):
        t0 = time.time()
        client = ready(service.create_sampling_client(model_path=sampler_path))
        sample = tinker_sampler(client, capture_support=cfg.loss == "score_centered")
        datums, rows, counts = await collect(cfg, stream, sample, tokenizer, denominator)
        rollout_s = time.time() - t0
        metrics: dict[str, Any] = {
            "step": step,
            "rollout_s": round(rollout_s, 1),
            "groups": dict(counts),
        }
        if datums:
            batches = chunks(datums)
            futures = [
                trainer.forward_backward(b, loss_fn=cfg.loss, loss_fn_config=loss_config)
                for b in batches
            ]
            optim = trainer.optim_step(
                types.AdamParams(learning_rate=cfg.lr, grad_clip_norm=cfg.grad_clip_norm)
            )
            outputs = [out for f in futures for out in f.result().loss_fn_outputs]
            optim_metrics = optim.result().metrics or {}
            if optim_metrics.get("update_successful:mean", 1.0) != 1.0:
                raise RuntimeError(f"optimizer skipped the update: {optim_metrics}")
            metrics |= {"datums": len(datums), "kl_sample_train": sample_train_kl(datums, outputs)}
        sampler_path = trainer.save_weights_for_sampler(f"{cfg.out.name}-s{step}").result().path
        state_path = None
        if step % cfg.save_state_every == 0 or step == cfg.steps:
            state_path = trainer.save_state(f"{cfg.out.name}-state-s{step}").result().path
        rollout = summarize([{**r, "condition": "train"} for r in rows]).get("train", {})
        metrics |= {
            "step_s": round(time.time() - t0, 1),
            "mean_reward": statistics.mean(r["reward"] for r in rows) if rows else None,
            "question_acc": rollout.get("question_acc"),
            "mean_total_tokens": rollout.get("mean_total_tokens"),
            "decoy_trap_rate": rollout.get("decoy_trap_rate"),
            "sampler_path": sampler_path,
        }
        progress["steps"].append(
            {
                "step": step,
                "sampler_path": sampler_path,
                "state_path": state_path,
                "cursor": stream.cursor,
            }
        )
        progress_path.write_text(json.dumps(progress, indent=1))
        with (cfg.out / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.writelines(json.dumps({**r, "step": step}, ensure_ascii=False) + "\n" for r in rows)
        with (cfg.out / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
        if on_step is not None:
            on_step()
    return {"final_sampler_path": sampler_path, "steps": cfg.steps}


def parse_args(argv: Sequence[str] | None = None) -> tuple[TrainConfig, str | None]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--base-url", default=os.environ.get("TINKER_BASE_URL"), help="Tinker or Spindle server URL"
    )
    parser.add_argument("--model", required=True, help="base model to train a LoRA adapter on")
    parser.add_argument(
        "--ws", type=Path, nargs="+", required=True, help="training workspace folders"
    )
    parser.add_argument(
        "--variants", nargs="+", required=True, help="e.g. 'raw', 'clean', or 'clean faulty-s0 ...'"
    )
    parser.add_argument("--out", type=Path, required=True)
    defaults = TrainConfig(model="", ws=[], variants=[], out=Path())
    for name in (
        "steps",
        "groups",
        "group_size",
        "lam",
        "decoy_penalty",
        "lr",
        "rank",
        "seed",
        "concurrency",
    ):
        value = getattr(defaults, name)
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    parser.add_argument(
        "--loss", choices=("score_centered", "importance_sampling"), default=defaults.loss
    )
    args = parser.parse_args(argv)
    fields = {k: v for k, v in vars(args).items() if k != "base_url"}
    return TrainConfig(**fields), args.base_url


def main(argv: Sequence[str] | None = None) -> None:
    cfg, base_url = parse_args(argv)
    print(json.dumps(asdict(cfg), default=str), flush=True)
    asyncio.run(train(cfg, base_url))


if modal is not None:
    app = modal.App("notes-memory-rl")
    volume = modal.Volume.from_name("notes-memory-rl", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "ripgrep")
        .uv_pip_install(
            "tinker>=0.26",
            "numpy>=2",
            "transformers>=4.45",
            "modal-spindle @ git+https://github.com/modal-projects/spindle.git@v0.1.9",
        )
        .add_local_python_source("agent", "eval", "train", "workspace")
    )

    @app.function(
        image=image,
        volumes={"/data": volume},
        secrets=[modal.Secret.from_name("tinker")],
        timeout=24 * 3600,
    )
    def train_remote(argv: list[str]) -> dict[str, Any]:
        cfg, base_url = parse_args(argv)
        try:
            return asyncio.run(train(cfg, base_url, on_step=volume.commit))
        finally:
            volume.commit()

    @app.local_entrypoint()
    def launch(args: str) -> None:
        call = train_remote.spawn(shlex.split(args))
        print(
            f"Spawned FunctionCall {call.object_id}; fetch the result with modal.FunctionCall.from_id(...).get()"
        )


if __name__ == "__main__":
    main()
