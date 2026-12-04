"""Run a LoRA capacity and reasoning experiment with the stock Tinker SDK."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from xml.etree import ElementTree

import httpx
import numpy as np
import tinker
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from benchmark import STOP_MARKERS, Problem, build_splits, grade
from probes import TIERS, Scores, forgetting_scores

TIMEOUT = 3600
MODES = ("answer_sft", "worked_sft", "rft", "grpo", "forgetting_sft")
SFT_NAMES = {"answer_sft": "answer", "worked_sft": "worked", "rft": "rft"}
EVAL_CHUNK = 8192
GROUPS, GROUP_SIZE, CREDIT_TOKENS = 8, 8, 4096
PREFIXES = {
    "train": (
        "Chapter One. On a %s morning, the door of the %s opened.",
        ("rainy", "foggy", "windy", "bright", "cold", "quiet", "humid", "late"),
        ("inn", "library", "workshop", "bakery"),
    ),
    "tier2": (
        "Chapter One. As %s settled over the %s, someone rang the bell.",
        ("dusk", "snow", "darkness", "mist", "summer", "winter", "night", "silence"),
        ("station", "observatory", "farmhouse", "hotel"),
    ),
    "tier3": (
        "Field Notes. A report on a %s visiting a %s for the first time.",
        (
            "reporter",
            "photographer",
            "naturalist",
            "historian",
            "guide",
            "cartographer",
            "editor",
            "teacher",
        ),
        ("reserve", "museum", "harbor", "village"),
    ),
    "tier4": (
        '"""Python utilities for %s using %s."""\nfrom __future__ import annotations',
        (
            "dates",
            "coordinates",
            "tree traversal",
            "file paths",
            "graph search",
            "intervals",
            "tables",
            "text",
        ),
        ("typed functions", "immutable data", "iterators", "dataclasses"),
    ),
}


@dataclass(frozen=True)
class SequenceRow:
    prefix: list[int]
    completion: list[int]

    def datum(self, weight: float) -> tinker.Datum:
        tokens = self.prefix + self.completion
        return tinker.Datum(
            model_input=tinker.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData.from_numpy(
                    np.array(tokens[1:], dtype=np.int64)
                ),
                "weights": tinker.TensorData.from_numpy(
                    np.array(
                        [0.0] * (len(self.prefix) - 1)
                        + [weight] * len(self.completion),
                        dtype=np.float32,
                    )
                ),
            },
        )


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sample(
    sampler: tinker.SamplingClient,
    prefix: list[int],
    n: int,
    max_tokens: int,
    *,
    seed: int | None = None,
    rl: bool = False,
    raw_text: bool = False,
) -> list[tinker.types.SampledSequence]:
    params = tinker.SamplingParams(
        max_tokens=max_tokens,
        temperature=1.0,
        top_p=1.0 if rl or raw_text else 0.95,
        top_k=64 if rl else -1,
        seed=seed,
    )
    result = sampler.sample(tinker.ModelInput.from_ints(prefix), n, params).result(
        TIMEOUT
    )
    if len(result.sequences) != n:
        raise ValueError(f"expected {n} samples, got {len(result.sequences)}")
    return list(result.sequences)


def encode_prompt(tokenizer: PreTrainedTokenizerBase, problem: Problem) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": problem.prompt}],
        reasoning_effort="low",
        clear_thinking=False,
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(rendered, str) or not rendered.rstrip().endswith("<think>"):
        raise ValueError(
            "the reasoning chat template must open <think> in the generation prompt"
        )
    return tokenizer.encode(rendered, add_special_tokens=False)


def is_correct(
    tokenizer: PreTrainedTokenizerBase, problem: Problem, tokens: list[int]
) -> bool:
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    return isinstance(text, str) and grade(problem, text)


def sample_split(
    sampler: tinker.SamplingClient,
    prompts: dict[str, list[int]],
    problems: Sequence[Problem],
    draws: int,
    args: argparse.Namespace,
    seed_offset: int,
) -> list[list[list[int]]]:
    def complete(pair: tuple[int, Problem]) -> list[list[int]]:
        index, problem = pair
        return [
            seq.tokens
            for seq in sample(
                sampler,
                prompts[problem.id],
                draws,
                args.max_tokens,
                seed=seed_offset + index,
            )
        ]

    with ThreadPoolExecutor(args.concurrency) as pool:
        return list(pool.map(complete, enumerate(problems)))


def evaluate(
    sampler: tinker.SamplingClient,
    tokenizer: PreTrainedTokenizerBase,
    problems: Sequence[Problem],
    prompts: dict[str, list[int]],
    args: argparse.Namespace,
) -> dict[str, object]:
    completions = sample_split(sampler, prompts, problems, 4, args, 20261202)
    grades = {
        problem.id: [is_correct(tokenizer, problem, tokens) for tokens in group]
        for problem, group in zip(problems, completions, strict=True)
    }
    return {
        "avg@1": sum(sum(draws) for draws in grades.values()) / (4 * len(grades)),
        "best@4": sum(any(draws) for draws in grades.values()) / len(grades),
        "grades": grades,
    }


def supervised_rows(
    method: str,
    tokenizer: PreTrainedTokenizerBase,
    problems: Sequence[Problem],
    prompts: dict[str, list[int]],
    completions: Sequence[Sequence[list[int]]],
    max_tokens: int,
) -> list[SequenceRow]:
    rows = []
    stop_ids = {tokenizer.convert_tokens_to_ids(marker) for marker in STOP_MARKERS}
    for index, problem in enumerate(problems):
        prefix = prompts[problem.id]
        answer = f"Answer: {problem.answer}"
        if method == "answer_sft":
            rows.append(
                SequenceRow(
                    prefix + tokenizer.encode("</think>", add_special_tokens=False),
                    tokenizer.encode(answer, add_special_tokens=False),
                )
            )
        elif method == "worked_sft":
            body = tokenizer.encode(
                f"{problem.worked}</think>{answer}", add_special_tokens=False
            )
            stop = tokenizer.encode("<|user|>", add_special_tokens=False)
            rows.append(SequenceRow(prefix, body + stop))
        else:
            for tokens in completions[index]:
                if (
                    tokens
                    and len(tokens) < max_tokens
                    and tokens[-1] in stop_ids
                    and is_correct(tokenizer, problem, tokens)
                ):
                    rows.append(SequenceRow(prefix, tokens))
    if not rows:
        raise ValueError(f"no usable sequences for {method}")
    return rows


def shuffled_batches[T](
    rows: Sequence[T], size: int, seed: int | str
) -> Iterator[list[T]]:
    if not rows:
        raise ValueError("cannot schedule an empty dataset")
    rng = random.Random(seed)
    pending: list[T] = []
    while True:
        while len(pending) < size:
            epoch = list(rows)
            rng.shuffle(epoch)
            pending.extend(epoch)
        yield pending[:size]
        del pending[:size]


def token_batches(
    rows: Sequence[SequenceRow], limit: int
) -> Iterator[list[SequenceRow]]:
    batch: list[SequenceRow] = []
    size = 0
    for row in rows:
        length = len(row.prefix) + len(row.completion) - 1
        if batch and size + length > limit:
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += length
    if batch:
        yield batch


def nll(
    trainer: tinker.TrainingClient, rows: Sequence[SequenceRow], limit: int = EVAL_CHUNK
) -> np.ndarray:
    values = []
    for batch in token_batches(rows, limit):
        result = trainer.forward(
            [row.datum(1.0) for row in batch], "cross_entropy"
        ).result(TIMEOUT)
        for row, output in zip(batch, result.loss_fn_outputs, strict=True):
            logprobs = output["logprobs"].to_numpy().reshape(-1)
            if len(logprobs) != len(row.prefix) + len(row.completion) - 1:
                raise ValueError("trainer logprobs do not align to shifted targets")
            targets = logprobs[len(row.prefix) - 1 :]
            if not np.isfinite(targets).all():
                raise ValueError("nonfinite target logprobs")
            values.append(-math.fsum(targets))
    return np.asarray(values)


def optimize(
    trainer: tinker.TrainingClient,
    datums: list[tinker.Datum],
    loss: tinker.types.LossFnType | Literal["score_centered"],
    lr: float,
) -> None:
    # Spindle extends the wire loss enum with score_centered.
    trainer.forward_backward(datums, cast(tinker.types.LossFnType, loss)).result(
        TIMEOUT
    )
    result = trainer.optim_step(
        tinker.AdamParams(
            learning_rate=lr,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.0,
            grad_clip_norm=1.0,
        )
    ).result(TIMEOUT)
    metrics = result.metrics or {}
    if (
        metrics.get("update_successful:mean", 1) != 1
        or metrics.get("skipped_nonfinite", 0)
        or any(not math.isfinite(value) for value in metrics.values())
    ):
        raise RuntimeError("trainer rejected the optimizer update")


def rollout_datum(
    prefix: list[int], sequence: tinker.types.SampledSequence, advantage: float
) -> tinker.Datum:
    tokens = prefix + sequence.tokens
    count = len(sequence.tokens)
    scores, seq_id = sequence.logprobs, sequence.sequence_id
    if not prefix or not count or not seq_id or scores is None or len(scores) != count:
        raise ValueError(
            "GRPO requires captured sequence IDs and one logprob per sampled token"
        )
    if any(not math.isfinite(score) or score > 0 for score in scores):
        raise ValueError("invalid sampling logprobs")
    padding = [0.0] * (len(prefix) - 1)
    prompt = tinker.PromptProvenanceSpan
    sampled = tinker.SampledProvenanceSpan
    loss_inputs = {
        "target_tokens": tinker.TensorData.from_numpy(
            np.array(tokens[1:], dtype=np.int64)
        ),
        "weights": tinker.TensorData.from_numpy(
            np.array(padding + [1.0] * count, dtype=np.float32)
        ),
        "logprobs": tinker.TensorData.from_numpy(
            np.array(padding + scores, dtype=np.float32)
        ),
        "advantages": tinker.TensorData.from_numpy(
            np.array(
                padding + [advantage / (GROUPS * GROUP_SIZE * CREDIT_TOKENS)] * count,
                dtype=np.float32,
            )
        ),
    }
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs=loss_inputs,
    ).with_provenance(
        model_input=[prompt(sequence_id=seq_id, offset=0, length=len(prefix))]
        + (
            [sampled(sequence_id=seq_id, offset=0, length=count - 1)]
            if count > 1
            else []
        ),
        loss_fn_inputs=(
            [prompt(sequence_id=seq_id, offset=1, length=len(prefix) - 1)]
            if len(prefix) > 1
            else []
        )
        + [sampled(sequence_id=seq_id, offset=0, length=count)],
    )


def grpo_batch(
    sampler: tinker.SamplingClient,
    tokenizer: PreTrainedTokenizerBase,
    group: Sequence[Problem],
    prompts: dict[str, list[int]],
    args: argparse.Namespace,
    step: int,
) -> tuple[list[tinker.Datum], dict[str, list[bool]]]:
    def rollout(pair: tuple[int, Problem]) -> list[tinker.types.SampledSequence]:
        index, problem = pair
        seed = args.seed * 1_000_000 + step * GROUPS + index
        return sample(
            sampler,
            prompts[problem.id],
            GROUP_SIZE,
            args.max_tokens,
            seed=seed,
            rl=True,
        )

    datums, grades = [], {}
    with ThreadPoolExecutor(GROUPS) as pool:
        for problem, seqs in zip(
            group, pool.map(rollout, enumerate(group)), strict=True
        ):
            rewards = [is_correct(tokenizer, problem, seq.tokens) for seq in seqs]
            grades[problem.id] = rewards
            mean = sum(rewards) / GROUP_SIZE
            if 0 < mean < 1:
                datums.extend(
                    rollout_datum(prompts[problem.id], seq, reward - mean)
                    for seq, reward in zip(seqs, rewards, strict=True)
                )
    return datums, grades


def reasoning_run(
    service: tinker.ServiceClient,
    tokenizer: PreTrainedTokenizerBase,
    args: argparse.Namespace,
) -> None:
    splits = build_splits()
    prompts = {
        p.id: encode_prompt(tokenizer, p)
        for p in itertools.chain.from_iterable(splits.values())
    }
    base_samples: dict[str, list[list[list[int]]]] = {}
    if args.mode in ("prepare_reasoning", "base_eval", "rft", "grpo"):
        sampler = service.create_sampling_client(base_model=args.model).result(TIMEOUT)
        if args.mode == "base_eval":
            write_json(
                args.output / "eval-000000.json",
                evaluate(sampler, tokenizer, splits["test"], prompts, args),
            )
            return
        signature = hashlib.sha256(
            json.dumps([args.model, args.max_tokens, prompts]).encode()
        ).hexdigest()
        if args.base_samples and args.base_samples.exists():
            cache = json.loads(args.base_samples.read_text())
            if cache["signature"] != signature:
                raise ValueError(
                    "base samples were produced with a different model, split or prompt format"
                )
            base_samples = cache["samples"]
        else:
            base_samples = {
                name: sample_split(sampler, prompts, splits[name], 2, args, seed)
                for name, seed in (("train", 20261200), ("val", 20261584))
            }
            if args.base_samples:
                write_json(
                    args.base_samples, {"signature": signature, "samples": base_samples}
                )
        if args.mode == "prepare_reasoning":
            return

    def supervised(name: str) -> list[SequenceRow]:
        return supervised_rows(
            args.mode,
            tokenizer,
            splits[name],
            prompts,
            base_samples.get(name, []),
            args.max_tokens,
        )

    if args.mode == "grpo":
        mixed = []
        for problem, group in zip(splits["train"], base_samples["train"], strict=True):
            if sum(is_correct(tokenizer, problem, tokens) for tokens in group) == 1:
                mixed.append(problem)
        schedule = shuffled_batches(
            sorted(mixed, key=lambda p: p.id), GROUPS, f"grpo:{args.seed}"
        )
    else:
        validation = supervised("val")
        batches = shuffled_batches(
            supervised("train"), 32, f"{SFT_NAMES[args.mode]}:{args.seed}"
        )

    trainer = create_trainer(service, args)
    if args.mode == "grpo":
        path = trainer.save_weights_for_sampler("update-000000").result(TIMEOUT).path
    eval_steps = {args.steps}
    if args.mode == "grpo" and args.steps >= 16:
        eval_steps.add(16)
    for step in range(1, args.steps + 1):
        lr = args.lr * min(step / 2, 1.0)
        if args.mode == "grpo":
            sampler = service.create_sampling_client(
                model_path=path, record_stability_info=True
            ).result(TIMEOUT)
            datums, rewards = grpo_batch(
                sampler, tokenizer, next(schedule), prompts, args, step
            )
            if datums:
                optimize(trainer, datums, "score_centered", lr)
            write_json(args.output / f"rollout-{step:06}.json", rewards)
        else:
            batch = next(batches)
            weight = 1 / sum(len(row.completion) for row in batch)
            optimize(trainer, [row.datum(weight) for row in batch], "cross_entropy", lr)
        if args.mode == "grpo" or (step in eval_steps and not args.validation_only):
            path = (
                trainer.save_weights_for_sampler(f"update-{step:06}")
                .result(TIMEOUT)
                .path
            )
        if step in eval_steps:
            results: dict[str, object] = {}
            if args.mode != "grpo":
                bits = math.fsum(nll(trainer, validation, limit=120_000)) / math.log(2)
                results["val_bits_per_token"] = bits / sum(
                    len(row.completion) for row in validation
                )
            if not args.validation_only:
                sampler = service.create_sampling_client(model_path=path).result(
                    TIMEOUT
                )
                results.update(
                    sampler_path=path,
                    **evaluate(sampler, tokenizer, splits["test"], prompts, args),
                )
            write_json(args.output / f"eval-{step:06}.json", results)
        print(f"update {step}/{args.steps}", flush=True)


def create_trainer(
    service: tinker.ServiceClient, args: argparse.Namespace
) -> tinker.TrainingClient:
    return service.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_attn=True,
        train_mlp=True,
        train_unembed=False,
    ).result(TIMEOUT)


def arxiv_abstracts() -> list[str]:
    atom = "{http://www.w3.org/2005/Atom}"
    first, last = "2026-11-21", "2026-12-01"
    rows: dict[str, str] = {}
    seen: set[str] = set()
    with httpx.Client(timeout=45, follow_redirects=True) as client:
        for start in range(0, 2400, 200):
            response = client.get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": "submittedDate:[202611210000 TO 202612012359]",
                    "start": start,
                    "max_results": 200,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
            response.raise_for_status()
            entries = ElementTree.fromstring(response.content).findall(f"{atom}entry")
            for item in entries:
                source = item.findtext(f"{atom}id", "").rsplit("v", 1)[0]
                published = item.findtext(f"{atom}published", "")[:10]
                abstract = " ".join(item.findtext(f"{atom}summary", "").split())
                if (
                    first <= published <= last
                    and len(abstract) >= 450
                    and "/abs/" in source
                    and abstract.casefold() not in seen
                    and source not in rows
                ):
                    rows[source] = abstract
                    seen.add(abstract.casefold())
            if len(rows) >= 384 or len(entries) < 200:
                break
            time.sleep(3)
    if len(rows) < 384:
        raise ValueError("the arXiv feed returned fewer than 384 distinct abstracts")
    result = list(rows.values())
    random.Random(20261201).shuffle(result)
    return result[:384]


def prepare_forgetting(
    service: tinker.ServiceClient,
    tokenizer: PreTrainedTokenizerBase,
    args: argparse.Namespace,
) -> None:
    abstracts = (
        json.loads(args.abstracts.read_text()) if args.abstracts else arxiv_abstracts()
    )
    if not args.abstracts:
        offset = (
            (381, 719, 1031).index(args.seed) * 128
            if args.seed in (381, 719, 1031)
            else 0
        )
        abstracts = abstracts[offset : offset + 128]
    if len(abstracts) != 128 or not all(
        isinstance(item, str) and item.strip() for item in abstracts
    ):
        raise ValueError(
            "--abstracts must contain 128 nonempty abstract strings in probe order"
        )
    sampler = service.create_sampling_client(base_model=args.model).result(TIMEOUT)
    bos = tokenizer.encode("[gMASK]<sop>", add_special_tokens=False)
    seen: set[tuple[int, ...]] = set()

    def generate(kind: str, index: int) -> tuple[SequenceRow, list[float]]:
        seed = (
            202_612_010_000
            + args.seed * 1_000_000
            + ("train", *TIERS).index(kind) * 100_000
            + index
        )
        if kind == "tier5":
            prefix = bos
            completion = tokenizer.encode(abstracts[index], add_special_tokens=False)[
                :256
            ]
        else:
            template, left, right = PREFIXES["train" if kind == "tier1" else kind]
            prompt_index = index % (len(left) * len(right))
            prompt = template % (
                left[prompt_index // len(right)],
                right[prompt_index % len(right)],
            )
            marker = "#" if kind == "tier4" else ""
            prefix = tokenizer.encode(
                f"[gMASK]<sop>{prompt}\n\n{marker} Entry {args.seed}-{prompt_index}.\n\n",
                add_special_tokens=False,
            )
            completion = sample(sampler, prefix, 1, 256, seed=seed, raw_text=True)[
                0
            ].tokens
        response = sampler.compute_logprobs(
            tinker.ModelInput.from_ints(prefix + completion)
        ).result(TIMEOUT)
        scores = response[len(prefix) :]
        if (
            not completion
            or len(scores) != len(completion)
            or any(
                value is None or not math.isfinite(value) or value > 1e-6
                for value in scores
            )
        ):
            raise ValueError("sampler returned invalid teacher-forced scores")
        return SequenceRow(prefix, completion), [
            float(v) for v in scores if v is not None
        ]

    def collect(kind: str, goal: int) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        bits = 0.0
        maximum = 3_200_000 if kind == "train" else (128 if kind == "tier5" else 1024)
        with ThreadPoolExecutor(args.concurrency) as pool:
            for start in range(0, maximum, 32):
                jobs = [
                    pool.submit(generate, kind, i)
                    for i in range(start, min(start + 32, maximum))
                ]
                for index, job in enumerate(jobs, start):
                    row, logprobs = job.result()
                    key = tuple(row.completion)
                    if key in seen:
                        continue
                    seen.add(key)
                    if kind == "train":
                        cumulative = np.cumsum(-np.asarray(logprobs) / math.log(2))
                        take = min(
                            len(logprobs),
                            int(np.searchsorted(cumulative, goal - bits)) + 1,
                        )
                        bits += float(cumulative[take - 1])
                    else:
                        take = len(logprobs)
                    records.append(
                        {
                            "id": f"{args.seed}/{kind}/{index}",
                            "prefix": row.prefix,
                            "completion": row.completion[:take],
                            "base_logprobs": logprobs[:take],
                        }
                    )
                    if (kind == "train" and bits >= goal) or (
                        kind != "train" and len(records) == 128
                    ):
                        return records
        raise ValueError(f"could not fill {kind} corpus")

    short = collect("train", min(args.bits, 65_536))
    write_json(args.output / f"train-{min(args.bits, 65_536)}.json", {"rows": short})
    for tier in TIERS:
        write_json(args.output / f"{tier}.json", {"rows": collect(tier, 128)})
    if args.bits > 65_536:
        seen.clear()
        for tier in TIERS:
            saved = json.loads((args.output / f"{tier}.json").read_text())
            seen.update(tuple(row["completion"]) for row in saved["rows"])
        write_json(
            args.output / f"train-{args.bits}.json",
            {"rows": collect("train", args.bits)},
        )


def save_scores(path: Path, scores: Scores) -> None:
    np.savez_compressed(path, allow_pickle=False, **scores)


def forgetting_run(service: tinker.ServiceClient, args: argparse.Namespace) -> None:
    splits = {}
    for name in ("train", *TIERS):
        label = f"train-{args.bits}" if name == "train" else name
        payload = json.loads((args.corpus / f"{label}.json").read_text())
        rows = [
            SequenceRow(row["prefix"], row["completion"]) for row in payload["rows"]
        ]
        if not rows or any(not row.prefix or not row.completion for row in rows):
            raise ValueError(f"{label} needs nonempty prefix and completion tokens")
        splits[name] = rows
    if args.single_sequence:
        splits["train"] = splits["train"][:1]
    train_rows = splits["train"]
    limit = min(
        16_384,
        max(1024, math.ceil(sum(len(row.completion) for row in train_rows) / 16)),
    )
    rng = random.Random(args.seed)

    def stream() -> Iterator[list[SequenceRow]]:
        order = train_rows[:]
        while True:
            rng.shuffle(order)
            yield from token_batches(order, limit)

    trainer = create_trainer(service, args)
    batches = stream()
    baseline = {name: nll(trainer, rows) for name, rows in splits.items()}
    save_scores(args.output / "scores-000000.npz", baseline)
    steps = args.steps
    last_scored, fraction, crossed = 0, 0.0, None

    def save_adapter(step: int) -> None:
        path = (
            trainer.save_weights_for_sampler(f"forgetting-{step:06}")
            .result(TIMEOUT)
            .path
        )
        write_json(args.output / f"adapter-{step:06}.json", {"sampler_path": path})

    if args.export:
        save_adapter(0)
    for step in range(1, steps + 1):
        if args.single_sequence:
            batch = train_rows
        else:
            batch = next(batches)
        optimize(
            trainer,
            [row.datum(1.0) for row in batch],
            "cross_entropy",
            args.lr * min(step / 15, 1.0),
        )
        if (
            step in (1, 4, 8, 16, 32, 64, steps)
            or (
                crossed is None
                and step - last_scored >= (10 if fraction >= 0.99 else 40)
            )
            or (crossed is not None and (step - crossed) % 10 == 0)
        ):
            scores = {name: nll(trainer, rows) for name, rows in splits.items()}
            save_scores(args.output / f"scores-{step:06}.npz", scores)
            point = forgetting_scores(baseline, scores)
            write_json(args.output / f"metrics-{step:06}.json", point)
            fraction = float(point["memorized_fraction"])
            last_scored = step
            if crossed is None and fraction >= 0.999:
                crossed = step
            print(
                f"update {step}/{steps}, memorized fraction {fraction:.4f}", flush=True
            )
        if args.export and step == 1:
            save_adapter(step)
        if crossed is not None and step >= crossed + 40:
            break


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=(*MODES, "prepare_reasoning", "base_eval", "prepare_forgetting")
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=os.getenv("TINKER_BASE_URL"))
    parser.add_argument(
        "--tokenizer", help="Hub tokenizer ID or local tokenizer directory"
    )
    parser.add_argument(
        "--rank", type=int, choices=range(1, 33), default=1, metavar="1..32"
    )
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--base-samples", type=Path)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="score SFT validation NLL without sampling the test set",
    )
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--bits", type=int, default=65_536)
    parser.add_argument("--abstracts", type=Path)
    parser.add_argument("--single-sequence", action="store_true")
    parser.add_argument(
        "--export",
        action="store_true",
        help="publish mechanism adapters at updates 0 and 1",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    forgetting = args.mode in ("forgetting_sft", "prepare_forgetting")
    if args.seed is None:
        args.seed = 381 if forgetting else 1
    if args.steps is None:
        args.steps = (
            1
            if args.single_sequence
            else (
                {65_536: 700, 524_288: 1200, 4_194_304: 1600}.get(args.bits, 700)
                if forgetting
                else 32
            )
        )
    if (
        args.steps < 1
        or args.bits < 1
        or args.max_tokens < 1
        or args.concurrency < 1
        or not 0 < args.lr < math.inf
    ):
        parser.error(
            "steps, bits, max-tokens, concurrency and learning rate must be positive"
        )
    if args.validation_only and args.mode not in SFT_NAMES:
        parser.error("--validation-only requires an SFT or RFT mode")
    if args.mode == "forgetting_sft" and not args.corpus:
        parser.error("forgetting_sft requires --corpus")
    if args.mode == "prepare_reasoning" and not args.base_samples:
        parser.error("prepare_reasoning requires --base-samples")
    if args.single_sequence and (args.mode != "forgetting_sft" or args.steps != 1):
        parser.error("--single-sequence is a one-update forgetting_sft diagnostic")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        parser.error("--output must be an empty directory or a new path")
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        name: value
        for name, value in vars(args).items()
        if name not in ("base_url", "output")
    }
    write_json(
        args.output / "config.json",
        {
            name: str(value) if isinstance(value, Path) else value
            for name, value in config.items()
        },
    )
    service = tinker.ServiceClient(base_url=args.base_url)
    status: Literal["success", "errored", "interrupted"] = "success"
    try:
        if args.mode == "forgetting_sft":
            forgetting_run(service, args)
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
            if tokenizer is None:
                raise ValueError("could not load the model tokenizer")
            if args.mode == "prepare_forgetting":
                prepare_forgetting(service, tokenizer, args)
            else:
                reasoning_run(service, tokenizer, args)
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except BaseException:
        status = "errored"
        raise
    finally:
        try:
            service.close(status).result(60)
        except Exception:
            if status == "success":
                raise


if __name__ == "__main__":
    main()
