"""Reader agent: multi-turn tool use over a workspace, reusing every sampled token ID exactly.

    python agent.py run --model-path tinker://.../sampler_weights/step-24 \
        --ws data/ws/bcp-test-00 data/ws/bcp-test-01 \
        --variants raw clean faulty faulty-silent --out runs/eval-armB
    python agent.py write-notes --model MODEL --ws data/ws/* --out data/notes.jsonl
    python agent.py propose-decoys --model MODEL --ws data/ws/* --out data/decoys.jsonl

Rollouts target GLM-family chat templates: tool calls are `<tool_call>name<arg_key>k</arg_key>
<arg_value>v</arg_value></tool_call>` and tool results start with `<|observation|>`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker
from tinker import types
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from eval import episode_diag, read_jsonl
from workspace import (
    BOOL_ARGS,
    INT_ARGS,
    TOOL_SCHEMAS,
    Workspace,
    WorkspaceTools,
    decoy_messages,
    needs_model_decoy,
    note_messages,
    opaque_path,
    parse_decoys,
    parse_note,
    valid_decoy,
    wrap_text,
)

try:
    import spindle
except ImportError:  # Only score-centered training needs the Spindle client extension.
    spindle = None

# ---------------------------------------------------------------------------------------------
# Sampled turns
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Support:
    """The sampler's normalized top-k distribution at each generated token (CSR layout)."""

    ids: list[int]
    offsets: list[int]  # len(tokens) + 1
    logprobs: list[float]


@dataclass(frozen=True)
class Completion:
    tokens: list[int]
    logprobs: list[float]  # with a Support, the sampled tokens' logprobs under that support
    stop_reason: str
    support: Support | None = None


@dataclass(frozen=True)
class Turn:
    prompt: list[int]  # the whole transcript so far; extends the previous prompt and completion
    completion: Completion


Sampler = Callable[[list[int], types.SamplingParams], Awaitable[Completion]]


class RolloutError(RuntimeError):
    """A sampling failure. The caller drops the episode instead of training on it."""


def ready[C](client: C) -> C:
    """The client itself: Tinker 0.38+ returns futures from `ServiceClient.create_*` calls."""
    result = getattr(client, "result", None)
    return result() if callable(result) else client


def tinker_sampler(client: tinker.SamplingClient, *, capture_support: bool = False) -> Sampler:
    """Sample one completion; with `capture_support`, also record the sampler's top-k support."""
    if capture_support and spindle is None:
        raise RuntimeError("score_centered needs the Spindle client: pip install modal-spindle")

    async def sample(prompt: list[int], params: types.SamplingParams) -> Completion:
        model_input = types.ModelInput.from_ints(prompt)
        if not capture_support:
            seq = (await client.sample_async(model_input, 1, params)).sequences[0]
            return Completion(list(seq.tokens), list(seq.logprobs or []), str(seq.stop_reason))
        future = spindle.sample_with_replay(
            client, model_input, sampling_params=params, return_sampling_probabilities=True
        )
        seq = (await future.result_async()).sequences[0]
        r = seq.replay
        if r.sampling_mask_ids is None or r.sampling_mask_logprobs is None:
            raise RolloutError("the server returned no sampler supports; score_centered needs them")
        support = Support(r.sampling_mask_ids, r.sampling_mask_offsets, r.sampling_mask_logprobs)
        return Completion(seq.tokens, r.sampling_logprobs, seq.stop_reason, support)

    return sample


async def run_bounded[T](
    jobs: Sequence[Callable[[], Awaitable[T]]], max_concurrent: int
) -> list[T | BaseException]:
    """Run whole episodes, at most `max_concurrent` at a time.

    Each episode holds its slot across all of its turns. Admitting a new episode only when another
    finishes keeps the number of live transcripts within the sampler's KV prefix cache, so every
    turn prefills only its new suffix instead of the whole transcript.
    """
    slots = asyncio.Semaphore(max_concurrent)

    async def one(job: Callable[[], Awaitable[T]]) -> T:
        async with slots:
            return await job()

    return await asyncio.gather(*(one(j) for j in jobs), return_exceptions=True)


# ---------------------------------------------------------------------------------------------
# Chat template: rendering, tool-call parsing and prefix-preserving extension
# ---------------------------------------------------------------------------------------------

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
ROLE_MARKERS = {"tool": "<|observation|>", "user": "<|user|>", "system": "<|system|>"}
STOP_TOKENS = ("<|observation|>", "<|user|>", "<|endoftext|>")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")
_TOOL_ARG = re.compile(r"\s*<arg_key>([^<>]+)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_TOOL_TAG = re.compile(r"</?(?:tool_call|arg_key|arg_value)>")


def render(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] = (),
    reasoning_effort: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    return tokenizer.apply_chat_template(
        list(messages),
        tools=list(tools) or None,
        reasoning_effort=reasoning_effort,
        clear_thinking=False,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def encode_chat(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] = (),
    reasoning_effort: str | None = None,
) -> list[int]:
    text = render(tokenizer, messages, tools=tools, reasoning_effort=reasoning_effort)
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, str]

    def typed(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in self.arguments.items():
            value = value.strip()
            if key in INT_ARGS and re.fullmatch(r"-?\d+", value):
                out[key] = int(value)
            elif key in BOOL_ARGS:
                out[key] = value.lower() in ("true", "1", "yes")
            else:
                out[key] = value
        return out

    def as_chat(self, call_id: str) -> dict[str, Any]:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class ParsedTurn:
    thinking_complete: bool
    content: str
    calls: tuple[ToolCall, ...] = ()
    error: str | None = None


def _parse_call(body: str) -> ToolCall:
    name, delimiter, rest = body.strip().partition("<arg_key>")
    if not _TOOL_NAME.fullmatch(name := name.strip()):
        raise ValueError("Invalid tool name")
    remaining, args = delimiter + rest, {}
    while remaining.strip():
        if (m := _TOOL_ARG.match(remaining)) is None:
            raise ValueError("Invalid tool argument markup")
        key, value = m.groups()
        if key in args or _TOOL_TAG.search(value):
            raise ValueError("Duplicate key or nested tool markup")
        args[key], remaining = value, remaining[m.end() :]
    return ToolCall(name, args)


def parse_turn(text: str) -> ParsedTurn:
    """Split a completion into visible content and tool calls after its reasoning block."""
    text = text.removeprefix("<|assistant|>")
    for marker in STOP_TOKENS:
        text = text.removesuffix(marker)
    _, closed, output = text.removeprefix(THINK_OPEN).partition(THINK_CLOSE)
    if not closed:
        return ParsedTurn(False, "")
    content, calls = [], []
    while True:
        visible, opening, rest = output.partition("<tool_call>")
        content.append(visible)
        if not opening:
            return ParsedTurn(True, "".join(content).strip(), tuple(calls))
        body, closing, output = rest.partition("</tool_call>")
        if not closing:
            return ParsedTurn(True, "".join(content).strip(), error="Unclosed tool call")
        try:
            calls.append(_parse_call(body))
        except ValueError as exc:
            return ParsedTurn(True, "".join(content).strip(), error=str(exc))


def extend_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: Sequence[int],
    sampled: Sequence[int],
    followups: Sequence[Mapping[str, Any]],
    *,
    tool_calls: Sequence[Mapping[str, Any]] = (),
    reasoning_effort: str | None = None,
) -> list[int]:
    """The next prompt: the previous prompt and sampled tokens verbatim, then only the new suffix.

    Re-encoding the whole transcript can change earlier token IDs, which would train on tokens the
    sampler never produced and break the server's prefix cache.
    """
    if not prompt or not sampled or not followups:
        raise ValueError("Expected a prompt, a completion and at least one follow-up message")
    assistant = {"role": "assistant", "content": "", "tool_calls": list(tool_calls)}
    kw: dict[str, Any] = {"tools": TOOL_SCHEMAS, "reasoning_effort": reasoning_effort}
    prefix = render(tokenizer, [assistant], add_generation_prompt=False, **kw)
    full = render(tokenizer, [assistant, *followups], **kw)
    if not full.startswith(prefix):
        raise ValueError("Chat template rewrote the assistant prefix")
    suffix, marker = full[len(prefix) :], ROLE_MARKERS[followups[0]["role"]]
    if not suffix.startswith(marker):
        raise ValueError(f"Chat template follow-up did not start with {marker}")
    marker_ids = tokenizer.encode(marker, add_special_tokens=False)
    if list(sampled[-len(marker_ids) :]) == marker_ids:  # the sampler stopped on the marker
        suffix = suffix[len(marker) :]
    return [*prompt, *sampled, *tokenizer.encode(suffix, add_special_tokens=False)]


# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------

SYSTEM_NOTES = """You answer research questions using a workspace of files that you can only see through your tools.

Workspace layout:
- raw_files/: the source documents (web pages saved as text, grouped by website).
- notes/: a knowledge base about raw_files/ written earlier by a note-taking agent ({notes_hint}). Start with {entry}.

The documents needed to answer are in raw_files/, among many unrelated documents. Tool outputs are capped at {cap_kb:.0f}KB, so prefer targeted searches and reads over dumping large files. When you are confident, call submit_answer with only the short answer."""
SYSTEM_RAW = """You answer research questions using a workspace of files that you can only see through your tools.

Workspace layout:
- raw_files/: the source documents (web pages saved as text).

The documents needed to answer are in raw_files/, among many unrelated documents. Tool outputs are capped at {cap_kb:.0f}KB, so prefer targeted searches and reads over dumping large files. When you are confident, call submit_answer with only the short answer."""
VERIFY_HINT = """

Notes can be incomplete, out of date, or inconsistent with each other. Verify against raw_files/ (each document note's 'source:' line names its raw file) whenever a note looks suspicious, stale, conflicting, or missing details, and trust raw_files/ over notes when they disagree."""
RETRIEVAL_TASK = (
    "Find the documents in raw_files/ that contain the knowledge needed to answer the question "
    "below; the answer itself is not in the workspace. Submit the paths of the most useful "
    "documents (at most {n}, most useful first) with submit_answer, separated by ' | '."
    "\n\nQuestion:\n{query}"
)


def system_prompt(tree: Path, *, notes: bool, verify: bool, cap_bytes: int) -> str:
    if not notes:
        return SYSTEM_RAW.format(cap_kb=cap_bytes / 1024)
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in (tree / "notes").iterdir())
    entry = "notes/INDEX.md" if (tree / "notes/INDEX.md").is_file() else "notes/README.md"
    hint = "top-level entries: " + ", ".join(entries[:8]) if entries else entry
    text = SYSTEM_NOTES.format(entry=entry, notes_hint=hint, cap_kb=cap_bytes / 1024)
    return text + VERIFY_HINT if verify else text


def session_prompt(questions: Sequence[str], *, retrieval: bool = False) -> str:
    if retrieval:
        return RETRIEVAL_TASK.format(n=5, query=questions[0])
    if len(questions) == 1:
        return questions[0]
    head = (
        f"Answer all {len(questions)} questions below. When you are done, call submit_answer once "
        "with the answers in order, separated by ' | ' (for example: 'answer 1 | answer 2 | answer 3')."
    )
    return head + "".join(f"\n\nQuestion {i}: {q}" for i, q in enumerate(questions, 1))


# ---------------------------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RolloutConfig:
    max_turns: int = 28
    turn_max_tokens: int = 4_096
    context_limit: int = 65_536
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 64
    reasoning_effort: str = "low"
    verify_prompt: bool = False
    cap_bytes: int = 16_384


@dataclass
class Episode:
    answer: str | None
    termination: str
    turns: list[Turn]
    calls: list[dict[str, Any]]

    @property
    def total_tokens(self) -> int:
        """Context length at the end: prompt, every completion and every tool result."""
        last = self.turns[-1]
        return len(last.prompt) + len(last.completion.tokens)


def _token_ids(tokenizer: PreTrainedTokenizerBase, names: Sequence[str]) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(t) for t in names]
    return [i for i in ids if isinstance(i, int) and i >= 0 and i != tokenizer.unk_token_id]


def _check(c: Completion, turn: int) -> None:
    if not c.tokens:
        raise RolloutError(f"empty completion at turn {turn}")
    if len(c.logprobs) != len(c.tokens) or not all(math.isfinite(x) and x <= 0 for x in c.logprobs):
        raise RolloutError(f"missing, misaligned or invalid logprobs at turn {turn}")


async def run_episode(
    sample: Sampler,
    tokenizer: PreTrainedTokenizerBase,
    tools: WorkspaceTools,
    system: str,
    question: str,
    cfg: RolloutConfig,
) -> Episode:
    """One episode: sample, run the tool calls, append only the new suffix, repeat."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}"},
    ]
    prompt = encode_chat(
        tokenizer, messages, tools=TOOL_SCHEMAS, reasoning_effort=cfg.reasoning_effort
    )
    stop = _token_ids(tokenizer, STOP_TOKENS)
    other_roles = set(_token_ids(tokenizer, ("<|user|>", "<|endoftext|>")))
    ep = Episode(None, "turn_limit", [], [])
    for t in range(cfg.max_turns):
        budget = min(cfg.turn_max_tokens, cfg.context_limit - len(prompt) - 64)
        if budget < 256:
            ep.termination = "context_limit"
            break
        params = types.SamplingParams(
            max_tokens=budget,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            stop=stop or None,
        )
        completion = await sample(prompt, params)
        _check(completion, t)
        ep.turns.append(Turn(prompt, completion))
        if completion.stop_reason == "length":
            ep.termination = "generation_limit"
            break
        parsed = parse_turn(tokenizer.decode(completion.tokens, skip_special_tokens=False))
        if not parsed.thinking_complete:
            ep.termination = "format_error"
            break
        if submitted := next((c for c in parsed.calls if c.name == "submit_answer"), None):
            ep.answer, ep.termination = submitted.typed().get("answer", "").strip(), "submitted"
            ep.calls.append(
                {"turn": t, "name": "submit_answer", "args": {"answer": ep.answer[:300]}}
            )
            break
        if not parsed.calls and parsed.error is None:
            ep.answer, ep.termination = parsed.content or None, "no_tool_call"
            break
        if completion.tokens[-1] in other_roles:
            ep.termination = "format_error"
            break
        if t == cfg.max_turns - 1:
            break
        followups: list[dict[str, Any]] = []
        if parsed.error is not None:
            msg = f"Error: could not parse the tool call ({parsed.error}). Use the documented <tool_call> format."
            followups.append({"role": "tool", "content": msg})
        for i, call in enumerate(parsed.calls):
            result = await asyncio.to_thread(tools.call, call.name, call.typed())
            followups.append({"role": "tool", "tool_call_id": f"c{t}_{i}", "content": result.text})
            args = {k: v[:300] if isinstance(v, str) else v for k, v in call.typed().items()}
            ep.calls.append(
                {
                    "turn": t,
                    "name": call.name,
                    "args": args,
                    "touched": list(result.touched[:50]),
                    "error": result.error,
                }
            )
        prompt = extend_prompt(
            tokenizer,
            prompt,
            completion.tokens,
            followups,
            tool_calls=[c.as_chat(f"c{t}_{i}") for i, c in enumerate(parsed.calls)],
            reasoning_effort=cfg.reasoning_effort,
        )
        if len(prompt) > cfg.context_limit - 512:
            ep.termination = "context_limit"
            break
    if not ep.turns:
        raise RolloutError("the prompt leaves no room to sample")
    return ep


async def run_session(
    sample: Sampler,
    tokenizer: PreTrainedTokenizerBase,
    ws: Workspace,
    variant: str,
    qids: Sequence[str],
    cfg: RolloutConfig,
    *,
    sample_index: int = 0,
) -> tuple[dict[str, Any], list[Turn]]:
    """Run one session and return its episode row (with diagnostics) and its sampled turns."""
    tree = ws.tree(variant)
    notes = variant != "raw" and (tree / "notes").is_dir()
    system = system_prompt(tree, notes=notes, verify=cfg.verify_prompt, cap_bytes=cfg.cap_bytes)
    question = session_prompt([ws.queries[q].question for q in qids], retrieval=ws.retrieval)
    ep = await run_episode(
        sample, tokenizer, WorkspaceTools(tree, cfg.cap_bytes), system, question, cfg
    )
    labels = [ws.labels(variant)[q] for q in qids]
    golds = [ws.queries[q].answer for q in qids]
    row = {
        "condition": variant,
        "task": f"{ws.ws_id}/{'+'.join(qids)}",
        "ws_id": ws.ws_id,
        "qids": list(qids),
        "sample": sample_index,
        "answer": ep.answer,
        "termination": ep.termination,
        "n_turns": len(ep.turns),
        "total_tokens": ep.total_tokens,
        "calls": ep.calls,
        "diag": episode_diag(ep.calls, ep.answer, labels, golds, retrieval=ws.retrieval),
    }
    return row, ep.turns


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def connect(args: argparse.Namespace) -> tuple[tinker.SamplingClient, PreTrainedTokenizerBase]:
    service = tinker.ServiceClient(base_url=args.base_url)
    client = ready(
        service.create_sampling_client(
            model_path=args.model_path, base_model=None if args.model_path else args.model
        )
    )
    tokenizer = (
        AutoTokenizer.from_pretrained(args.tokenizer) if args.tokenizer else client.get_tokenizer()
    )
    return client, tokenizer


async def complete(
    sample: Sampler,
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
) -> str:
    """One single-turn completion, decoded."""
    prompt = encode_chat(tokenizer, messages, reasoning_effort="low")
    params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=1.0)
    completion = await sample(prompt, params)
    return tokenizer.decode(completion.tokens, skip_special_tokens=False)


async def evaluate(args: argparse.Namespace) -> None:
    client, tokenizer = connect(args)
    sample = tinker_sampler(client)
    cfg = RolloutConfig(
        max_turns=args.max_turns,
        turn_max_tokens=args.turn_max_tokens,
        verify_prompt=args.verify_prompt,
    )
    out = args.out / "episodes.jsonl"
    done = (
        {(r["condition"], r["task"], r["sample"]) for r in read_jsonl(out)}
        if out.exists()
        else set()
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    def job(
        ws: Workspace, variant: str, qids: tuple[str, ...], k: int
    ) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            row, _ = await run_session(sample, tokenizer, ws, variant, qids, cfg, sample_index=k)
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"{row['task']} {variant} acc={row['diag']['part_acc']:.2f} tokens={row['total_tokens']}",
                flush=True,
            )

        return run

    jobs = [
        job(ws, variant, qids, k)
        for ws in map(Workspace, args.ws)
        for variant in args.variants
        for qids in ws.sessions()
        for k in range(args.samples)
        if (variant, f"{ws.ws_id}/{'+'.join(qids)}", k) not in done
    ]
    failures = [
        r for r in await run_bounded(jobs, args.concurrency) if isinstance(r, BaseException)
    ]
    for exc in failures:
        print(f"episode failed: {type(exc).__name__}: {exc}", flush=True)
    print(f"wrote {len(jobs) - len(failures)} episodes to {out} ({len(failures)} failed)")


async def write_notes(args: argparse.Namespace) -> None:
    client, tokenizer = connect(args)
    sample = tinker_sampler(client)
    done = {r["docid"] for r in read_jsonl(args.out)} if args.out.exists() else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def job(doc: dict[str, Any]) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            messages = note_messages(
                opaque_path(doc.get("url", ""), doc["docid"]), wrap_text(doc["text"])
            )
            for temperature in (0.6, 1.0, 1.0):
                text = await complete(
                    sample, tokenizer, messages, max_tokens=6144, temperature=temperature
                )
                if note := parse_note(text):
                    with args.out.open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps({"docid": doc["docid"], "note": note}, ensure_ascii=False)
                            + "\n"
                        )
                    return
            print(f"no valid note for {doc['docid']}", flush=True)

        return run

    docs = {
        r["docid"]: r
        for ws in args.ws
        for r in read_jsonl(ws / "docs.jsonl")
        if r["docid"] not in done
    }
    await run_bounded([job(d) for d in docs.values()], args.concurrency)


async def propose_decoys(args: argparse.Namespace) -> None:
    client, tokenizer = connect(args)
    sample = tinker_sampler(client)
    done = {r["qid"] for r in read_jsonl(args.out)} if args.out.exists() else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def job(qid: str, answer: str, messages: list[dict[str, str]]) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            for _ in range(3):
                candidates = parse_decoys(
                    await complete(sample, tokenizer, messages, max_tokens=2048, temperature=0.7)
                )
                if any(valid_decoy(c, answer) for c in candidates):
                    with args.out.open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps({"qid": qid, "candidates": candidates}, ensure_ascii=False)
                            + "\n"
                        )
                    return

        return run

    jobs = []
    for path in args.ws:
        ws, texts = (
            Workspace(path),
            {r["docid"]: r["text"] for r in read_jsonl(path / "docs.jsonl")},
        )
        for q in ws.queries.values():
            sources = [texts[d] for d in q.gold + q.evidence if d in texts]
            if (
                q.qid not in done
                and needs_model_decoy(q.answer)
                and (msgs := decoy_messages(sources, q.answer))
            ):
                jobs.append(job(q.qid, q.answer, msgs))
    await run_bounded(jobs, args.concurrency)


def main(argv: Sequence[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--base-url", default=os.environ.get("TINKER_BASE_URL"), help="Tinker or Spindle server URL"
    )
    common.add_argument("--model", help="base model name")
    common.add_argument("--model-path", help="tinker:// sampler weights (overrides --model)")
    common.add_argument(
        "--tokenizer", help="Hugging Face tokenizer name or path (default: the server's)"
    )
    common.add_argument(
        "--concurrency", type=int, default=16, help="episodes or requests in flight"
    )
    common.add_argument("--ws", type=Path, nargs="+", required=True, help="workspace folders")
    common.add_argument("--out", type=Path, required=True, help="run folder (run) or JSONL file")
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", parents=[common], help="evaluate a model on workspace sessions")
    r.add_argument("--variants", nargs="+", required=True)
    r.add_argument("--samples", type=int, default=1, help="episodes per session")
    r.add_argument("--max-turns", type=int, default=28)
    r.add_argument("--turn-max-tokens", type=int, default=4096)
    r.add_argument(
        "--verify-prompt",
        action="store_true",
        help="tell the reader to check notes against raw_files/",
    )
    for name, text in (
        ("write-notes", "query-agnostic notes, one call per document"),
        ("propose-decoys", "model-proposed decoys"),
    ):
        sub.add_parser(name, parents=[common], help=text)
    args = parser.parse_args(argv)
    if not (args.model or args.model_path):
        parser.error("pass --model or --model-path")
    command = {"run": evaluate, "write-notes": write_notes, "propose-decoys": propose_decoys}[
        args.command
    ]
    asyncio.run(command(args))


if __name__ == "__main__":
    main()
