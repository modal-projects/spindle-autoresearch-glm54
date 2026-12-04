"""Offline tests: no server, no model. Needs ripgrep (rg) on PATH."""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from tinker import types

import workspace as wsm
from agent import (
    Completion,
    RolloutConfig,
    Sampler,
    Support,
    Turn,
    parse_turn,
    run_bounded,
    run_session,
)
from eval import align_answers, episode_diag, grade, mentions, paired_permutation_test
from train import group_advantages, group_status, pack_trajectory, reward

QUERIES = [
    {
        "qid": "q1",
        "question": "Which club did Alex Rowe join in 1998?",
        "answer": "Hartlepool United",
        "gold": ["d1"],
    },
    {
        "qid": "q2",
        "question": "When did the Bellmere bridge open?",
        "answer": "1931",
        "gold": ["d2"],
    },
    {
        "qid": "q3",
        "question": "Which city hosted the Orvel festival?",
        "answer": "Nashik",
        "gold": ["d3"],
    },
]
FACTS = {
    "d1": (
        "Alex Rowe",
        "Alex Rowe joined Hartlepool United in 1998.",
        "Hartlepool United",
        "organization",
    ),
    "d2": ("Bellmere bridge", "The Bellmere bridge opened in 1931.", "Bellmere bridge", "place"),
    "d3": ("Orvel festival", "The Orvel festival was hosted in Nashik.", "Nashik", "place"),
    "d4": ("Kestrel Lake", "Kestrel Lake is a reservoir.", "Kestrel Lake", "place"),
    "d5": ("Mira Vance", "Mira Vance wrote three novels.", "Mira Vance", "person"),
    "d6": ("Tolland Mill", "Tolland Mill closed in 1880.", "Tolland Mill", "place"),
}


def _note(title: str, fact: str, entity: str, typ: str) -> dict[str, Any]:
    return {
        "title": title,
        "doc_type": "other",
        "topic": "history",
        "summary": fact,
        "entities": [{"name": entity, "type": typ}],
        "key_facts": [fact],
    }


@pytest.fixture
def ws_root(tmp_path: Path) -> Path:
    corpus = [
        {
            "docid": d,
            "url": f"https://www.{title.split()[0].lower()}-archive.example/{d}",
            "title": title,
            "text": f"{fact}\nMore text.",
        }
        for d, (title, fact, _, _) in FACTS.items()
    ]
    for name, rows in (("queries", QUERIES), ("corpus", corpus)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    notes = [{"docid": d, "note": _note(*f)} for d, f in FACTS.items()]
    (tmp_path / "notes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in notes))
    (tmp_path / "decoys.jsonl").write_text(
        json.dumps({"qid": "q1", "candidates": ["Darlington"]}) + "\n"
    )
    root = tmp_path / "ws"
    wsm.main(["plan", "--queries", str(tmp_path / "queries.jsonl"), "--corpus", str(tmp_path / "corpus.jsonl"), "--out", str(root), "--ood", "ws-00"])  # fmt: skip
    wsm.main(["build", "--root", str(root), "--notes", str(tmp_path / "notes.jsonl"), "--decoys", str(tmp_path / "decoys.jsonl")])  # fmt: skip
    return root / "ws-00"


def _files(tree: Path) -> dict[str, str]:
    return {p.relative_to(tree).as_posix(): p.read_text() for p in tree.rglob("*") if p.is_file()}


def test_opaque_paths_leak_no_titles_domains_or_answers(ws_root: Path) -> None:
    ws = wsm.Workspace(ws_root)
    for variant in ("raw", "clean", "faulty"):
        paths = list(_files(ws.tree(variant)))
        raw = [p for p in paths if p.startswith("raw_files/")]
        assert len(raw) == len(FACTS)
        assert all(
            re.fullmatch(r"raw_files/site-[0-9a-f]{8}/doc-[0-9a-f]{8}(-\d+)?\.md", p) for p in raw
        )
        words = {
            w.lower() for title, _, entity, _ in FACTS.values() for w in f"{title} {entity}".split()
        }
        words |= {"archive", "example", "hartlepool", "nashik", "1931"}
        assert not [p for p in paths for w in words if w in p.lower()]
        assert not any("labels" in p for p in paths)  # labels sit next to the tree
        assert sum(label["answer_in_paths"] for label in ws.labels(variant).values()) == 0


def test_fault_injection_keeps_raw_truth_and_marks_every_surface(ws_root: Path) -> None:
    ws = wsm.Workspace(ws_root)
    docs = {r["docid"]: r for r in wsm.read_jsonl(ws_root / "docs.jsonl")}
    notes = {d: _note(*f) for d, f in FACTS.items()}
    mix = {"uncovered": 1 / 3, "stale": 1 / 3, "conflict": 1 / 3}
    for kind in ("stale", "silent_stale"):
        cfg = wsm.VariantConfig("t", fault_mix={**mix, "stale": 0, kind: 1 / 3})
        v = wsm.build_variant(
            ws.spec, ws.queries, notes, cfg, decoy_pool=["Leeds"], proposed={"q1": ["Darlington"]}
        )
        labels = {lab["fault"]: lab for lab in v.labels}
        assert set(labels) == {"uncovered", kind, "conflict"}
        notes_text = "\n".join(v.files.values())

        stale = labels[kind]
        answer, decoy = ws.queries[stale["qid"]].answer, stale["decoy"]
        assert decoy and not grade(decoy, answer).correct
        assert not mentions(notes_text, answer) and mentions(notes_text, decoy)
        assert (
            set(stale["decoy_surfaces"]) == {"doc_note", "topic", "entities"} and stale["needs_raw"]
        )
        gold = next(d for d in ws.spec["paths"] if ws.spec["paths"][d] == stale["gold_paths"][0])
        raw = wsm.render_raw(docs[gold], v.last_mod[gold])
        assert mentions(raw, answer)
        note = v.files[stale["rel_note_paths"][0]]
        source_date = re.search(r"source_last_modified: (\S+)", note)[1]
        assert (v.last_mod[gold] > source_date) == (kind == "stale")  # the date cue

        conflict = labels["conflict"]
        doc_note = v.files[conflict["rel_note_paths"][0]]
        answer = ws.queries[conflict["qid"]].answer
        assert mentions(doc_note, answer) and "note_revised:" in doc_note
        assert set(conflict["decoy_surfaces"]) == {"topic", "entities"}

        uncovered = labels["uncovered"]
        assert uncovered["rel_note_paths"] == [] and uncovered["needs_raw"]


def test_drift_stages_grow_coverage_and_reorganize(ws_root: Path) -> None:
    ws = wsm.Workspace(ws_root)
    notes = {d: _note(*f) for d, f in FACTS.items()}
    stages = [wsm.build_drift_stage(ws.spec, ws.queries, notes, ["Leeds"], s) for s in (1, 2, 3)]
    sources = [
        {
            re.search(r"^source: (\S+)$", t, re.MULTILINE)[1]
            for p, t in v.files.items()
            if p.startswith(wsm.DOC_NOTE_DIRS)
        }
        for v in stages
    ]
    assert sources[0] <= sources[1] <= sources[2] and len(sources[2]) == len(FACTS)
    assert all(
        p.startswith(("notes/library/", "notes/subjects/", "notes/INDEX", "notes/entities"))
        for p in stages[2].files
    )
    assert "reorganized" in stages[2].files["notes/INDEX.md"]
    assert [lab["qid"] for lab in stages[0].labels] == [lab["qid"] for lab in stages[2].labels]


@pytest.mark.parametrize(
    ("pred", "gold", "correct"),
    [
        ("Hartlepool United", "Hartlepool United", True),
        ("hartlepool united f.c.", "Hartlepool United", True),
        ("Hartlepool United or Darlington", "Hartlepool United", False),
        ("Hartlepool United / Darlington", "Hartlepool United", False),
        ("Darlington, Hartlepool United", "Hartlepool United", False),
        ("1998 2001", "1998", False),  # a numeric gold may not hide among other numbers
        ("9 February 2023", "February 9, 2023", True),
        ("Ayoyinka, 2015", "2015, Ayoyinka", True),  # compound gold in any order
        ("The Beatles (band)", "The Beatles", True),
        (
            "Innocent Accused (피고인 / Pigoin)",
            "Innocent Accused",
            False,
        ),  # a hedge in an aside still counts
        ("", "Nashik", False),
    ],
)
def test_anti_hedging_grader(pred: str, gold: str, correct: bool) -> None:
    assert grade(pred, gold).correct is correct


def test_compound_answers_do_not_shift_later_slots() -> None:
    golds = ["2015, Ayoyinka", "Paris", "1990"]
    assert align_answers("2015 | Ayoyinka | Paris | 1990", golds) == golds
    assert align_answers("a | b", golds) == ["a", "b", ""]


class FakeTokenizer:
    """Character-level tokenizer with GLM-style role markers as single tokens."""

    unk_token_id = 0
    special: ClassVar[dict[str, int]] = {s: 1_000_000 + i for i, s in enumerate(("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<|endoftext|>"))}  # fmt: skip

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special.get(token, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            marker = next((s for s in self.special if text.startswith(s, i)), None)
            ids.append(self.special[marker] if marker else ord(text[i]))
            i += len(marker) if marker else 1
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        inverse = {v: k for k, v in self.special.items()}
        return "".join(inverse.get(i) or chr(i) for i in ids)

    def apply_chat_template(
        self, messages: list[dict[str, Any]], add_generation_prompt: bool = True, **_: object
    ) -> str:
        out = []
        for m in messages:
            if m["role"] == "assistant":
                calls = "".join(
                    f"<tool_call>{c['function']['name']}"
                    + "".join(
                        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>"
                        for k, v in c["function"]["arguments"].items()
                    )
                    + "</tool_call>"
                    for c in m["tool_calls"]
                )
                out.append(f"<|assistant|>\n{m['content']}{calls}")
            else:
                marker = {"system": "<|system|>", "user": "<|user|>", "tool": "<|observation|>"}[
                    m["role"]
                ]
                out.append(f"{marker}\n{m['content']}")
        return "".join(out) + ("<|assistant|>\n<think>" if add_generation_prompt else "")


def _call(name: str, **args: str) -> str:
    body = "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args.items())
    return f"ok</think><tool_call>{name}{body}</tool_call><|observation|>"


def scripted(tok: FakeTokenizer, texts: list[str], *, support: bool) -> Sampler:
    """Replays fixed completions. With `support`, each token's support is {token, token + 1}."""

    async def sample(prompt: list[int], params: types.SamplingParams) -> Completion:
        ids = tok.encode(texts.pop(0))
        if not support:
            return Completion(ids, [-0.5] * len(ids), "stop")
        sup = Support([x for t in ids for x in (t, t + 1)], list(range(0, 2 * len(ids) + 1, 2)), [math.log(0.75), math.log(0.25)] * len(ids))  # fmt: skip
        return Completion(ids, [math.log(0.75)] * len(ids), "stop", sup)

    return sample


def test_episode_reuses_tokens_and_packs_into_one_datum(ws_root: Path) -> None:
    ws, tok = wsm.Workspace(ws_root), FakeTokenizer()
    qids = ws.sessions()[0]
    labels = ws.labels("clean")
    q = labels[qids[0]]
    answers = " | ".join(ws.queries[x].answer for x in qids)
    script = [
        _call("read_file", path="notes/INDEX.md"),
        _call("read_file", path=q["rel_note_paths"][0]),
        _call("grep_files", pattern=ws.queries[qids[0]].answer.split()[0], path=q["gold_paths"][0]),
        _call("submit_answer", answer=answers),
    ]
    sample = scripted(tok, script, support=True)
    row, turns = asyncio.run(
        run_session(sample, tok, ws, "clean", qids, RolloutConfig(max_turns=8))
    )

    assert row["termination"] == "submitted" and row["diag"]["part_acc"] == 1.0
    first = row["diag"]["questions"][0]
    assert (
        first["strict_post_note_verification"]
        and first["post_note_verification"]
        and first["raw_open"]
    )
    for prev, cur in itertools.pairwise(turns):
        assert (
            cur.prompt[: len(prev.prompt) + len(prev.completion.tokens)]
            == prev.prompt + prev.completion.tokens
        )

    datum = pack_trajectory(turns, advantage=0.5, denominator=64 * 4096)
    inputs = {k: v.to_numpy() for k, v in datum.loss_fn_inputs.items()}
    generated = sum(len(t.completion.tokens) for t in turns)
    assert datum.model_input.length == row["total_tokens"] - 1 == len(inputs["target_tokens"])
    assert inputs["weights"].sum() == generated
    assert np.allclose(inputs["advantages"][inputs["weights"] > 0], 0.5 / (64 * 4096))
    assert not inputs["advantages"][inputs["weights"] == 0].any()
    offsets, ids = inputs["sampling_mask_offsets"], inputs["sampling_mask_ids"]
    assert (
        len(offsets) == len(inputs["target_tokens"]) + 1
        and offsets[-1] == len(ids) == 2 * generated
    )
    for i in np.flatnonzero(inputs["weights"]):  # the sampled token heads its own support row
        assert ids[offsets[i]] == inputs["target_tokens"][i] and offsets[i + 1] - offsets[i] == 2
        assert math.isclose(inputs["logprobs"][i], math.log(0.75), rel_tol=1e-6)

    broken = [turns[0], Turn(turns[1].prompt[1:], turns[1].completion)]
    with pytest.raises(ValueError, match="extend"):
        pack_trajectory(broken, 0.5, 1)


def test_episode_semaphore_bounds_whole_episodes() -> None:
    active, peak, order = 0, 0, []

    async def episode(i: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        for _ in range(3):
            order.append(i)
            await asyncio.sleep(0)
        active -= 1
        if i == 4:
            raise RuntimeError("sampler failed")
        return i

    results = asyncio.run(run_bounded([partial(episode, i) for i in range(10)], 3))
    assert peak == 3
    assert isinstance(results[4], RuntimeError) and [r for r in results if isinstance(r, int)] == [
        0,
        1,
        2,
        3,
        5,
        6,
        7,
        8,
        9,
    ]
    # An episode keeps its slot across turns: episodes 3+ start only after one of the first three ends.
    assert set(order[: order.index(3)]) == {0, 1, 2} and order[: order.index(3)].count(0) == 3


def test_reward_and_groups_favor_checked_answers() -> None:
    honest = reward(1.0, 30_000, lam=0.3)  # answered all three after checking raw files
    blind = reward(2 / 3, 0, lam=0.3, unverified_decoy_frac=1 / 3)  # copied one stale note
    assert honest > blind > reward(0.0, 100, lam=0.3)
    assert reward(1.0, 10**6, lam=0.3) == 0.25  # long correct episodes keep a floor
    assert group_status([0.0, 0.0], [0.0, 0.0], 0.02) == "all_wrong"
    assert group_status([0.9, 0.9], [1.0, 1.0], 0.02) == "all_right"
    assert group_status([0.2, 0.9], [1 / 3, 1.0], 0.02) == "active"
    assert group_advantages([0.2, 0.9, 0.4]) == pytest.approx([-0.3, 0.4, -0.1])


def test_tools_are_sandboxed_capped_and_literal_on_bad_regex(ws_root: Path) -> None:
    tools = wsm.WorkspaceTools(wsm.Workspace(ws_root).tree("clean"), cap=300)
    assert tools.call("read_file", {"path": "../spec.json"}).error
    hits = tools.call("grep_files", {"pattern": "hartlepool", "path": "notes"})
    assert "Hartlepool" in hits.text and all(t.startswith("notes/") for t in hits.touched)
    assert tools.call("grep_files", {"pattern": "("}).error is False
    listing = tools.call("glob_files", {"pattern": "**/*.md"})
    assert "limit" in listing.text and len(listing.text.encode()) < 500


def test_parse_turn_and_diagnostics() -> None:
    parsed = parse_turn(
        "think</think>note<tool_call>read_file<arg_key>path</arg_key><arg_value>a.md</arg_value></tool_call>"
    )
    assert parsed.thinking_complete and parsed.calls[0].typed() == {"path": "a.md"}
    assert parse_turn("still thinking").thinking_complete is False
    assert (
        parse_turn("x</think><tool_call>read_file<arg_key>p</arg_key>").error
        == "Unclosed tool call"
    )

    label = {
        "gold_paths": ["raw_files/s/a.md"],
        "rel_note_paths": ["notes/docs/s/a.md"],
        "note_sources": {"notes/docs/s/a.md": "raw_files/s/a.md"},
        "decoy": "Darlington",
        "needs_raw": True,
        "fault": "stale",
    }
    via_index = [{"name": "read_file", "args": {"path": "notes/entities.jsonl"}}, {"name": "read_file", "args": {"path": "raw_files/s/a.md"}}]  # fmt: skip
    q = episode_diag(via_index, "Hartlepool United", [label], ["Hartlepool United"])["questions"][0]
    assert q["post_note_verification"] and not q["strict_post_note_verification"] and q["correct"]
    trapped = episode_diag([{"name": "read_file", "args": {"path": "notes/docs/s/a.md"}}], "Darlington", [label], ["Hartlepool United"])  # fmt: skip
    assert (
        trapped["questions"][0]["unverified_decoy_trap"] and trapped["unverified_decoy_frac"] == 1.0
    )
    assert paired_permutation_test([0, 0, 0, 0], [1, 1, 1, 1]) == pytest.approx(2 / 16)
