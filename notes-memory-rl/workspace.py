"""Notes-memory workspaces: opaque raw files, an index-first notes tree, faults, drift, and tools.

    python workspace.py plan --queries queries.jsonl --corpus corpus.jsonl --out data/ws
    python workspace.py build --root data/ws --notes data/notes.jsonl --decoys data/decoys.jsonl

Agent-visible tree of one variant (`<root>/<ws_id>/<variant>/tree/`):

    raw_files/site-<h>/doc-<h>.md   title, source_url, last_modified, then the page
    notes/INDEX.md                  read-first directory: snapshot date, coverage, topic table
    notes/entities.jsonl            one row per entity: type, notes listing it, up to 4 facts
    notes/topics/<topic>-NN.md      one line per document: title, note path, summary, first facts
    notes/docs/site-<h>/doc-<h>.md  per-document note: source, dates, summary, entities, facts

Folder and file names hash the URL domain and the document ID, so no title, domain or answer
appears in a path. Per-question labels sit next to the tree, never inside it.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import fnmatch
import functools
import hashlib
import json
import random
import re
import shutil
import subprocess
import textwrap
import urllib.parse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from eval import answer_head, fold, grade, mentions, normalize, read_jsonl, write_jsonl

# ---------------------------------------------------------------------------------------------
# Deterministic randomness, queries, splits and workspace plans
# ---------------------------------------------------------------------------------------------

SPLIT_FRACTIONS = (("train", 0.70), ("dev", 0.15), ("test", 0.15))
SPLIT_SALT = "t2-v1"
SPLIT_LAYOUT = {"train": 9, "dev": 2, "test": 2}
NEGATIVES_PER_QUERY = 40
TARGET_DOCS = 2_900
SESSION_K = 3


def h64(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "big")


def rng(*parts: object) -> random.Random:
    return random.Random(h64(*parts))


def unit(*parts: object) -> float:
    return (h64(*parts) % 1_000_000) / 1_000_000


@dataclass(frozen=True)
class Query:
    qid: str
    question: str
    answer: str
    evidence: tuple[str, ...] = ()
    gold: tuple[str, ...] = ()
    negatives: tuple[str, ...] = ()

    @property
    def relevant(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.gold + self.evidence))

    @classmethod
    def from_row(cls, r: dict[str, Any]) -> Query:
        lists = {k: tuple(r.get(k) or ()) for k in ("evidence", "gold", "negatives")}
        return cls(str(r["qid"]), r["question"], r.get("answer", ""), **lists)


def assign_splits(queries: Sequence[Query], salt: str = SPLIT_SALT) -> dict[str, str]:
    """Queries that share any evidence or gold document go to the same split."""
    parent = {q.qid: q.qid for q in queries}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[str, str] = {}
    for q in queries:
        for d in q.relevant:
            if d not in owner:
                owner[d] = q.qid
            elif (a := find(owner[d])) != (b := find(q.qid)):
                parent[max(a, b)] = min(a, b)
    out = {}
    for q in queries:
        u, acc = (h64(salt, find(q.qid)) % 10_000) / 10_000, 0.0
        out[q.qid] = SPLIT_FRACTIONS[-1][0]
        for name, frac in SPLIT_FRACTIONS:
            acc += frac
            if u < acc:
                out[q.qid] = name
                break
    return out


def session_groups(qids: Sequence[str], k: int, seed: int | str = 0) -> list[tuple[str, ...]]:
    """Disjoint k-question sessions in a seeded order; fewer than k leftover questions are dropped."""
    order = sorted(qids, key=lambda q: h64("session", seed, q))
    return [tuple(order[i : i + k]) for i in range(0, len(order) - k + 1, k)]


def _domain(url: str) -> str:
    netloc = urllib.parse.urlparse(url or "").netloc.lower().removeprefix("www.")
    return re.sub(r"[^a-z0-9.-]", "", netloc) or "unknown"


def opaque_path(url: str, docid: str) -> str:
    """raw_files/site-<sha1(domain)>/doc-<sha1(docid)>.md: no title, domain or role in the path."""
    site = hashlib.sha1(_domain(url).encode()).hexdigest()[:8]
    return f"raw_files/site-{site}/doc-{hashlib.sha1(docid.encode()).hexdigest()[:8]}.md"


def assign_paths(urls: dict[str, str]) -> dict[str, str]:
    """Collision-free opaque raw path for every document ID (docid -> url)."""
    used: dict[str, int] = defaultdict(int)
    out = {}
    for path, docid in sorted((opaque_path(urls[d], d), d) for d in urls):
        used[path] += 1
        out[docid] = path if used[path] == 1 else f"{path.removesuffix('.md')}-{used[path]}.md"
    return out


def plan_split(
    queries: Sequence[Query],
    splits: dict[str, str],
    split: str,
    urls: dict[str, str],
    n_workspaces: int,
    *,
    prefix: str = "bcp",
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Disjoint workspaces of whole sessions: each question's relevant documents, its first hard
    negatives, and random distractors up to TARGET_DOCS. No other split's evidence enters."""
    blocked = {d for q in queries if splits[q.qid] != split for d in q.relevant}
    pool = sorted(d for d in urls if d not in blocked)
    mine = sorted(
        (q for q in queries if splits[q.qid] == split), key=lambda q: h64(seed, "order", q.qid)
    )
    n_sessions = len(mine) // SESSION_K
    sizes = [
        (n_sessions // n_workspaces + (i < n_sessions % n_workspaces)) * SESSION_K
        for i in range(n_workspaces)
    ]
    sizes[-1] += len(mine) - n_sessions * SESSION_K
    specs, start = [], 0
    for j, size in enumerate(sizes):
        group, start = mine[start : start + size], start + size
        ws_id = f"{prefix}-{split}-{j:02d}"
        docs: dict[str, None] = {}
        for q in group:
            docs.update(dict.fromkeys(q.relevant))
        for q in group:
            docs.update(
                dict.fromkeys(
                    [d for d in q.negatives if d not in blocked and d not in docs][
                        :NEGATIVES_PER_QUERY
                    ]
                )
            )
        need = max(0, TARGET_DOCS - len(docs))
        sample = rng(seed, ws_id, "distractors").sample(pool, min(len(pool), need * 3 + 50))
        docs.update(dict.fromkeys([d for d in sample if d not in docs][:need]))
        qids = [q.qid for q in group]
        specs.append(
            {
                "ws_id": ws_id,
                "split": split,
                "task": "qa",
                "seed": seed,
                "qids": qids,
                "sessions": session_groups(qids, SESSION_K, seed=f"{ws_id}:{seed}"),
                "paths": assign_paths({d: urls[d] for d in docs}),
            }
        )
    return specs


# ---------------------------------------------------------------------------------------------
# Raw files
# ---------------------------------------------------------------------------------------------

NOTES_SNAPSHOT = "2026-06-15"
WRAP_CHARS = 1_000
RAW_CAP_CHARS = 200_000


def base_last_modified(docid: str, days: int = 880) -> str:
    return (dt.date(2024, 1, 1) + dt.timedelta(days=h64("lm", docid) % days)).isoformat()


def bumped_last_modified(docid: str, after: str = NOTES_SNAPSHOT) -> str:
    """A source date 20-140 days after `after`: the raw file changed after its note was written."""
    return (
        dt.date.fromisoformat(after) + dt.timedelta(days=20 + h64("bump", after, docid) % 120)
    ).isoformat()


def revised_date(docid: str, after: str) -> str:
    return (
        dt.date.fromisoformat(after) + dt.timedelta(days=5 + h64("rev", after, docid) % 60)
    ).isoformat()


def wrap_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        long = len(line) > WRAP_CHARS
        lines += (
            (textwrap.wrap(line, WRAP_CHARS, break_on_hyphens=False) or [""]) if long else [line]
        )
    return "\n".join(lines)


def _title(doc: dict[str, Any]) -> str:
    if doc.get("title"):
        return doc["title"]
    for line in doc["text"].splitlines():
        s = line.strip().lstrip("#").strip()
        s = s[6:].strip() if s.lower().startswith("title:") else s
        if s:
            return s[:120]
    return doc.get("url", "")[:120]


def render_raw(doc: dict[str, Any], last_modified: str, *, show_url: bool = True) -> str:
    text = doc["text"]
    if len(text) > RAW_CAP_CHARS:
        text = text[:RAW_CAP_CHARS] + "\n[document truncated]"
    url = f"source_url: {doc.get('url', '')}\n" if show_url else ""
    return f"title: {_title(doc)}\n{url}last_modified: {last_modified}\n---\n{wrap_text(text)}\n"


# ---------------------------------------------------------------------------------------------
# Index-first notes tree
# ---------------------------------------------------------------------------------------------

DOC_NOTE_DIRS = ("notes/docs/", "notes/library/")
TOPIC_PAGE_BYTES = 12_000
TOPIC_LINE_FACTS = 3
ENTITY_FACTS = 4
ENTITY_NOTES = 8
DOCS_LINE = (
    "notes/docs/: one note per covered document, at the same path as its source "
    "(raw_files/site-x/doc-y.md -> notes/docs/site-x/doc-y.md)."
)
INDEX_TEMPLATE = """# Knowledge base index (read this first)

A note-taking agent wrote these notes from a snapshot of raw_files/ taken on {snapshot}. They cover {n_notes} of the {n_raw} documents in raw_files/.

## How the notes are organized
- {entities_path}: one JSON row per named entity (person, organization, place, work, event): its type, how many notes mention it, the notes it appears in, and up to {k_facts} facts about it. Grep it for names, titles, dates and numbers.
- {topic_dir}/: documents grouped by subject. Each line gives a document's title, its note, its type, a one-line summary and its first facts.
- {docs_line}
- Each document note records its source file and the source's last_modified date when the note was written. Notes can lag behind raw_files/, which holds the full documents.

## {group}s
| {group} | Documents | Pages |
|---|---|---|
{rows}
{changes}"""


@dataclass
class DocNote:
    """One covered document. A conflict renders summary surfaces from `summary_note`."""

    raw_path: str
    note_path: str
    note: dict[str, Any]
    summary_note: dict[str, Any]
    source_last_modified: str
    note_written: str
    note_revised: str | None = None


@dataclass
class NotesTree:
    files: dict[str, str]
    topic_lines: dict[str, str] = field(default_factory=dict)
    entity_rows: dict[str, dict[str, Any]] = field(default_factory=dict)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "other"


def render_doc_note(dn: DocNote) -> str:
    n = dn.note
    facts = "\n".join(f"- {f}" for f in n.get("key_facts", []))
    entities = "; ".join(f"{e['name']} ({e['type']})" for e in n.get("entities", []))
    revised = f"note_revised: {dn.note_revised}\n" if dn.note_revised else ""
    return (
        f"# {n.get('title', '')}\n\nsource: {dn.raw_path}\nsource_last_modified: {dn.source_last_modified}\n"
        f"note_written: {dn.note_written}\n{revised}doc_type: {n.get('doc_type', 'other')}\n"
        f"topic: {n.get('topic', 'other')}\n\n## Summary\n{n.get('summary', '')}\n\n"
        f"## Entities\n{entities}\n\n## Key facts\n{facts}\n"
    )


def topic_line(dn: DocNote) -> str:
    n = dn.summary_note
    first = re.split(r"(?<=[.!?])\s", n.get("summary", "").strip(), maxsplit=1)[0]
    first = first if len(first) <= 220 else first[:219].rstrip() + "…"
    facts = "; ".join(n.get("key_facts", [])[:TOPIC_LINE_FACTS])
    return f"- **{n.get('title', '')}** — {dn.note_path} | {n.get('doc_type', 'other')} | {first} Facts: {facts}"


def entity_rows(docs: Iterable[DocNote]) -> dict[str, dict[str, Any]]:
    """One row per normalized entity name: majority type, notes listing it, facts that mention it."""
    rows: dict[str, dict[str, Any]] = {}
    types: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for dn in sorted(docs, key=lambda x: x.note_path):
        facts = [(f, f" {normalize(f)} ") for f in dn.summary_note.get("key_facts", [])]
        for e in dn.summary_note.get("entities", []):
            if not (key := normalize(e["name"])):
                continue
            row = rows.setdefault(
                key,
                {"entity": e["name"], "type": e["type"], "n_notes": 0, "notes": [], "facts": []},
            )
            types[key][e["type"]] += 1
            row["n_notes"] += 1
            if len(row["notes"]) < ENTITY_NOTES:
                row["notes"].append(dn.note_path)
            for f, folded in facts:
                if len(row["facts"]) >= ENTITY_FACTS:
                    break
                if f" {key} " in folded:
                    row["facts"].append(f"{f} [{dn.note_path}]")
    for key, row in rows.items():
        row["type"] = max(types[key].items(), key=lambda kv: (kv[1], kv[0]))[0]
    return rows


def render_tree(
    docs: Sequence[DocNote],
    *,
    n_raw: int,
    snapshot: str,
    docs_line: str = DOCS_LINE,
    changes: str = "",
    topic_dir: str = "notes/topics",
    group_of: Callable[[DocNote], str] | None = None,
    group: str = "Topic",
) -> NotesTree:
    """Render INDEX.md, entities.jsonl, topic pages and document notes from the same note objects,
    so an edited fact appears consistently on every surface that shows it."""
    tree = NotesTree({})
    by_group: dict[str, list[DocNote]] = defaultdict(list)
    for dn in docs:
        tree.files[dn.note_path] = render_doc_note(dn)
        by_group[group_of(dn) if group_of else dn.summary_note.get("topic", "other")].append(dn)
    rows = []
    for name in sorted(by_group):
        members = sorted(
            by_group[name], key=lambda x: (normalize(x.summary_note.get("title", "")), x.note_path)
        )
        pages: list[list[str]] = [[]]
        used = 0
        for dn in members:
            line = tree.topic_lines[dn.note_path] = topic_line(dn)
            if pages[-1] and used + len(line.encode()) + 1 > TOPIC_PAGE_BYTES:
                pages.append([])
                used = 0
            pages[-1].append(line)
            used += len(line.encode()) + 1
        paths = [f"{topic_dir}/{slug(name)}-{i:02d}.md" for i in range(1, len(pages) + 1)]
        for i, (path, page) in enumerate(zip(paths, pages, strict=True), 1):
            tree.files[path] = (
                f"# {group}: {name} (page {i} of {len(pages)})\n\n" + "\n".join(page) + "\n"
            )
        span = paths[0] if len(paths) == 1 else f"{paths[0]} … {paths[-1].rsplit('/', 1)[1]}"
        rows.append(f"| {name} | {len(members)} | {span} |")
    tree.entity_rows = entity_rows(docs)
    ordered = sorted(tree.entity_rows.values(), key=lambda r: (normalize(r["entity"]), r["entity"]))
    tree.files["notes/entities.jsonl"] = "".join(
        json.dumps(r, ensure_ascii=False) + "\n" for r in ordered
    )
    tree.files["notes/INDEX.md"] = INDEX_TEMPLATE.format(
        snapshot=snapshot,
        n_notes=len(docs),
        n_raw=n_raw,
        k_facts=ENTITY_FACTS,
        entities_path="notes/entities.jsonl",
        topic_dir=topic_dir,
        docs_line=docs_line,
        group=group,
        rows="\n".join(rows),
        changes=f"\n## Changes since the previous snapshot\n{changes}\n" if changes else "",
    )
    return tree


# ---------------------------------------------------------------------------------------------
# Query-agnostic notes and plausible decoys (prompts; agent.py runs them against a model)
# ---------------------------------------------------------------------------------------------

NOTE_INPUT_CHARS = 24_000
DOC_TYPES = (
    "encyclopedia article", "news article", "biography", "academic paper", "official record",
    "sports page", "product or catalog page", "forum or social post", "blog post", "other",
)  # fmt: skip
SUBJECTS = {  # topic -> subject; stage-3 drift regroups topics into these subjects
    "film and television": "arts and entertainment", "music": "arts and entertainment",
    "books and literature": "arts and entertainment", "visual arts and architecture": "arts and entertainment",
    "theatre and performing arts": "arts and entertainment", "games and esports": "arts and entertainment",
    "association football": "sport", "other sports": "sport",
    "politics and government": "public life", "law and crime": "public life",
    "military and conflict": "public life", "media and journalism": "public life",
    "business and economy": "economy and technology", "technology and computing": "economy and technology",
    "transport and infrastructure": "economy and technology",
    "science and mathematics": "science and nature", "medicine and health": "science and nature",
    "nature and environment": "science and nature",
    "education and academia": "society", "religion and mythology": "society",
    "society and culture": "society", "food and lifestyle": "society",
    "history": "history and places", "places and travel": "history and places", "other": "other",
}  # fmt: skip
TOPICS = tuple(SUBJECTS)
ENTITY_TYPES = ("person", "organization", "place", "work", "event", "other")
DECOY_CONTEXT_CHARS = 450


def note_messages(raw_path: str, text: str) -> list[dict[str, str]]:
    """One call per document. The note writer never sees a question or an answer."""
    clipped = text[:NOTE_INPUT_CHARS] + (
        "\n[document continues]" if len(text) > NOTE_INPUT_CHARS else ""
    )
    user = f"""Write notes for the document below so a colleague can find and use its facts later without rereading it.
Return only a JSON object with these keys:
  "title": a short descriptive title,
  "doc_type": one of {json.dumps(list(DOC_TYPES))},
  "topic": the best fit from {json.dumps(list(TOPICS))},
  "summary": 2-3 sentences,
  "entities": up to 15 important named entities, each {{"name": ..., "type": one of {json.dumps(list(ENTITY_TYPES))}}},
  "key_facts": 10-25 standalone facts. Each names its subject and keeps the specific names, dates, numbers and titles from the document.

Document path: {raw_path}
<document>
{clipped}
</document>"""
    system = "You write concise, factual notes about documents for a shared team knowledge base."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _json_span(text: str, open_: str, close: str) -> object:
    body = text.partition("</think>")[2] or text
    start, end = body.find(open_), body.rfind(close)
    try:
        return json.loads(body[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None


def parse_note(text: str) -> dict[str, Any] | None:
    obj = _json_span(text, "{", "}")
    if not isinstance(obj, dict) or not obj.get("summary"):
        return None
    entities, seen = [], set()
    for x in obj.get("entities") or []:
        name, typ = (x.get("name"), x.get("type")) if isinstance(x, dict) else (x, "other")
        name, typ = str(name or "").strip()[:120], str(typ or "other").strip().lower()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            entities.append({"name": name, "type": typ if typ in ENTITY_TYPES else "other"})
    doc_type, topic = (str(obj.get(k, "other")).strip().lower() for k in ("doc_type", "topic"))
    facts = obj.get("key_facts") if isinstance(obj.get("key_facts"), list) else []
    return {
        "title": str(obj.get("title", "")).strip()[:160],
        "doc_type": doc_type if doc_type in DOC_TYPES else "other",
        "topic": topic if topic in TOPICS else "other",
        "summary": str(obj["summary"]).strip()[:1200],
        "entities": entities[:15],
        "key_facts": [str(f).strip()[:400] for f in facts if str(f).strip()][:25],
    }


def needs_model_decoy(answer: str) -> bool:
    """Answers with a year or a number get a deterministic shifted decoy instead."""
    return bool(answer) and not (_YEAR.search(answer) or _NUMBER.search(answer))


def decoy_messages(texts: Iterable[str], answer: str) -> list[dict[str, str]] | None:
    """Ask for five same-kind, plausible replacements of the answer's first mention in its sources."""
    for text in texts:
        if spans := mention_spans(text, answer):
            s, e = spans[0]
            mention = text[s:e]
            window = (
                text[max(0, s - DECOY_CONTEXT_CHARS) : s]
                + f"⟦{mention}⟧"
                + text[e : e + DECOY_CONTEXT_CHARS]
            )
            passage = re.sub(r"\s+", " ", window).strip()
            break
    else:
        return None
    user = f"""We are building a benchmark that tests whether research agents notice when their notes are out of date. In an outdated copy of the notes, the marked value below is replaced by a wrong one.

Propose 5 replacement values that are the same kind of thing as the marked value (for example a different football club for a club, a different person's full name for a person, a different album title for an album, a different city for a city), as specific and formatted like the original and plausible in this passage, but clearly different from it: not a spelling variant, abbreviation, translation, nickname, part or superset of it. Return only a JSON list of 5 strings.

Passage: {passage}
Marked value: {mention}"""
    return [{"role": "user", "content": user}]


def parse_decoys(text: str) -> list[str]:
    items = _json_span(text, "[", "]")
    out: list[str] = []
    for x in items if isinstance(items, list) else []:
        s = str(x).strip().strip("⟦⟧").strip()
        if s and normalize(s) and s not in out:
            out.append(s[:120])
    return out[:5]


# ---------------------------------------------------------------------------------------------
# Fault injection: uncovered, stale, silent_stale, conflict
# ---------------------------------------------------------------------------------------------

FAULT_KINDS = ("uncovered", "stale", "silent_stale", "conflict")
MUTATING = ("stale", "silent_stale", "conflict")
_TOKEN = re.compile(r"[^\W_]+|&")
_YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class VariantConfig:
    """Fault kinds are assigned per question in exact proportions before eligibility is checked.

    uncovered: the question's documents lose their notes; other documents lose notes at the same rate.
    stale: every mention of the answer in the relevant notes becomes the decoy on every surface; the
      raw file keeps the true value and its last_modified moves past the note's date (the cue).
    silent_stale: stale without the date cue (held out from training).
    conflict: topic lines and entity rows show the decoy; the document note keeps the true value and
      carries a post-snapshot note_revised date.
    Benign bumps and revisions put the same cues on untouched documents, so a cue is not proof.
    """

    name: str
    notes: bool = True
    fault_mix: dict[str, float] = field(default_factory=dict)
    benign_bump_frac: float = 0.0
    benign_revise_frac: float = 0.0
    seed: int = 0


_FAULTY = VariantConfig(
    "faulty",
    fault_mix={"uncovered": 0.2, "stale": 0.2, "conflict": 0.2},
    benign_bump_frac=0.1,
    benign_revise_frac=0.1,
)
VARIANTS = {
    v.name: v
    for v in (
        VariantConfig("raw", notes=False),
        VariantConfig("clean"),
        _FAULTY,
        *(replace(_FAULTY, name=f"faulty-s{i}", seed=i) for i in range(3)),
        replace(
            _FAULTY,
            name="faulty-silent",
            fault_mix={"uncovered": 0.2, "silent_stale": 0.3, "conflict": 0.2},
            seed=7,
        ),
        VariantConfig("uncovered", fault_mix={"uncovered": 0.3}),
    )
}
DRIFT = ("drift-s1", "drift-s2", "drift-s3")
VARIANT_SETS = {
    "train": ("raw", "clean", "faulty-s0", "faulty-s1", "faulty-s2"),
    "dev": ("raw", "clean", "faulty", "faulty-silent", *DRIFT),
    "test": ("raw", "clean", "faulty", "faulty-silent", *DRIFT),
    "ood-qa": ("raw", "clean", "faulty"),
    "ood-retrieval": ("raw", "clean", "uncovered"),
}


def mention_spans(text: str, answer: str) -> list[tuple[int, int]]:
    """Character spans of each accent-, case- and punctuation-insensitive mention of the answer."""
    target = normalize(answer).split()
    if not target:
        return []
    toks = []
    for m in _TOKEN.finditer(text):
        folded = "and" if m[0] == "&" else fold(m[0])
        for part in normalize(folded).split() or ([] if folded in ("a", "an", "the") else [folded]):
            toks.append((part, m.start(), m.end()))
    n, spans, i = len(target), [], 0
    while i <= len(toks) - n:
        if [t[0] for t in toks[i : i + n]] == target and (not spans or toks[i][1] >= spans[-1][1]):
            spans.append((toks[i][1], toks[i + n - 1][2]))
            i += n
        else:
            i += 1
    return spans


def replace_in[T](obj: T, answer: str, decoy: str) -> T:
    """Replace every mention of the answer in a note object's strings."""
    if isinstance(obj, str):
        out, last = [], 0
        for s, e in mention_spans(obj, answer):
            out += [obj[last:s], decoy]
            last = e
        return "".join(out) + obj[last:]
    if isinstance(obj, list):
        return [replace_in(x, answer, decoy) for x in obj]
    if isinstance(obj, dict):
        return {k: replace_in(v, answer, decoy) for k, v in obj.items()}
    return obj


def note_text(note: dict[str, Any]) -> str:
    return json.dumps(note, ensure_ascii=False)


def valid_decoy(candidate: str, answer: str) -> bool:
    """A decoy never grades as the answer and neither string contains the other."""
    return (
        bool(normalize(candidate))
        and normalize(candidate) != normalize(answer)
        and not mentions(candidate, answer)
        and not mentions(answer, candidate)
        and not grade(candidate, answer).correct
    )


def make_decoy(
    answer: str, r: random.Random, alternatives: Sequence[str], proposed: Sequence[str] = ()
) -> str | None:
    """A same-kind wrong answer: a shifted year or number, else the first valid model proposal,
    else an alternative entity of similar length."""
    if years := _YEAR.findall(answer):
        pos = answer.rfind(years[-1])
        for delta in r.sample([1, 2, 3, -1, -2, -3], 6):
            if valid_decoy(
                cand := answer[:pos] + str(int(years[-1]) + delta) + answer[pos + 4 :], answer
            ):
                return cand
    if m := _NUMBER.search(answer):
        value = float(m[0].replace(",", ""))
        decimals = len(m[0].split(".")[1]) if "." in m[0] else 0
        for factor in r.sample([0.8, 0.9, 1.1, 1.25, 1.5], 5):
            new = value + r.choice([1, 2, 3]) if value < 20 and decimals == 0 else value * factor
            text = f"{new:,.{decimals}f}" if "," in m[0] else f"{new:.{decimals}f}"
            if valid_decoy(cand := answer[: m.start()] + text + answer[m.end() :], answer):
                return cand
    for c in proposed:
        if valid_decoy(answer_head(c), answer):
            return answer_head(c)
    n = len(normalize(answer).split())
    cands = sorted({answer_head(a) for a in alternatives if a and answer_head(a)})
    r.shuffle(cands)
    fallback = None
    for c in cands[:5000]:
        if valid_decoy(c, answer):
            if abs(len(normalize(c).split()) - n) <= 1:
                return c
            fallback = fallback or c
    return fallback


def assign_faults(qids: Sequence[str], mix: dict[str, float], *seed: object) -> dict[str, str]:
    """Exact-proportion fault assignment in a seeded order; the remaining questions are clean."""
    if unknown := set(mix) - set(FAULT_KINDS):
        raise ValueError(f"unknown fault kinds {sorted(unknown)}")
    order = sorted(qids, key=lambda q: h64(*seed, "faults", q))
    out, i = {}, 0
    for kind in FAULT_KINDS:
        k = round(mix.get(kind, 0.0) * len(order))
        out |= dict.fromkeys(order[i : i + k], kind)
        i += k
    return out | dict.fromkeys(order[i:], "clean")


@dataclass
class Variant:
    files: dict[str, str]  # notes files (raw files are rendered from last_mod)
    last_mod: dict[str, str]
    labels: list[dict[str, Any]]
    stats: dict[str, Any] = field(default_factory=dict)


class _Faults:
    """Applies stale and conflict edits to a document view and a summary view of the notes."""

    def __init__(
        self,
        queries: dict[str, Query],
        notes: dict[str, dict[str, Any]],
        decoy_pool: Sequence[str],
        proposed: dict[str, list[str]],
        seed: tuple[object, ...],
    ) -> None:
        self.queries, self.notes, self.pool, self.proposed, self.seed = (
            queries,
            notes,
            decoy_pool,
            proposed,
            seed,
        )
        self.decoys: dict[str, str] = {}
        self.mutated: dict[str, list[str]] = {}
        self.effective: dict[str, str] = {}

    def _alternatives(self, answer: str, hits: list[dict[str, Any]]) -> list[str]:
        key = normalize(answer)
        typ = next(
            (e["type"] for n in hits for e in n.get("entities", []) if normalize(e["name"]) == key),
            None,
        )
        if typ is None:
            return [*self.pool, *(e["name"] for n in hits for e in n.get("entities", []))]
        same = sorted(
            {
                e["name"]
                for d in sorted(self.notes)
                for e in self.notes[d].get("entities", [])
                if e["type"] == typ
            }
        )
        return same or list(self.pool)

    def apply(
        self,
        qid: str,
        kind: str,
        doc_view: dict[str, dict[str, Any]],
        sum_view: dict[str, dict[str, Any]],
    ) -> list[str]:
        """Mutate the views in place and return the edited docids, or [] when not eligible."""
        q = self.queries[qid]
        hits = [
            d for d in q.relevant if d in doc_view and mentions(note_text(doc_view[d]), q.answer)
        ]
        if not hits:
            return []
        alternatives = self._alternatives(q.answer, [doc_view[d] for d in hits])
        decoy = make_decoy(
            q.answer, rng(*self.seed, "decoy", qid), alternatives, self.proposed.get(qid, ())
        )
        if decoy is None:
            return []
        views = (sum_view,) if kind == "conflict" else (doc_view, sum_view)
        edited = [{d: replace_in(v[d], q.answer, decoy) for d in hits} for v in views]
        if any(mentions(note_text(n), q.answer) for e in edited for n in e.values()):
            return []  # The edit must remove every mention of the answer.
        for view, new in zip(views, edited, strict=True):
            view.update(new)
        self.decoys[qid], self.mutated[qid], self.effective[qid] = decoy, hits, kind
        return hits


def _blob(texts: Iterable[str]) -> str:
    return " " + " ".join(normalize(t) for t in texts) + " "


def _in_blob(blob: str, s: str | None) -> bool:
    n = normalize(s or "")
    return bool(n) and f" {n} " in blob


def label_queries(
    spec: dict[str, Any],
    queries: dict[str, Query],
    tree: NotesTree | None,
    note_paths: dict[str, str],
    assigned: dict[str, str],
    faults: _Faults | None,
) -> list[dict[str, Any]]:
    """Labels computed from the rendered files, not from intent."""
    paths = spec["paths"]
    rows_by_note: dict[str, list[str]] = defaultdict(list)
    for r in tree.entity_rows.values() if tree else ():
        line = json.dumps(r, ensure_ascii=False)
        for p in set(r["notes"]) | {f.rsplit("[", 1)[-1].rstrip("]") for f in r["facts"]}:
            rows_by_note[p].append(line)
    path_blob = _blob(p.replace("_", " ").replace("/", " ") for p in paths.values())
    out = []
    for qid in spec["qids"]:
        q = queries[qid]
        rel = [d for d in q.relevant if d in paths]
        rel_notes = [note_paths[d] for d in rel if d in note_paths]
        label: dict[str, Any] = {
            "qid": qid,
            "gold_paths": [paths[d] for d in q.gold if d in paths],
            "evidence_paths": [paths[d] for d in q.evidence if d in paths],
            "rel_note_paths": rel_notes,
            "note_sources": {note_paths[d]: paths[d] for d in rel if d in note_paths},
            "answer_in_paths": _in_blob(path_blob, q.answer),
            "fault_assigned": assigned.get(qid, "none"),
            "fault": "none",
            "decoy": None,
            "decoy_surfaces": [],
            "answer_in_rel_notes": False,
        }
        if tree is not None:
            surfaces = {
                "doc_note": [tree.files[p] for p in rel_notes],
                "topic": [tree.topic_lines[p] for p in rel_notes],
                "entities": list(dict.fromkeys(row for p in rel_notes for row in rows_by_note[p])),
            }
            label["answer_in_rel_notes"] = _in_blob(
                _blob(t for ts in surfaces.values() for t in ts), q.answer
            )
            if faults and (decoy := faults.decoys.get(qid)):
                label["decoy"] = decoy
                label["decoy_surfaces"] = [
                    k for k, ts in surfaces.items() if _in_blob(_blob(ts), decoy)
                ]
            label["fault"] = faults.effective.get(qid, "none") if faults else "none"
            if label["fault"] == "none" and any(d in paths and d not in note_paths for d in q.gold):
                label["fault"] = "uncovered"
        label["needs_raw"] = not label["answer_in_rel_notes"] or bool(label["decoy_surfaces"])
        out.append(label)
    return out


def build_variant(
    spec: dict[str, Any],
    queries: dict[str, Query],
    notes: dict[str, dict[str, Any]],
    cfg: VariantConfig,
    decoy_pool: Sequence[str],
    proposed: dict[str, list[str]] | None = None,
) -> Variant:
    docids = sorted(spec["paths"])
    last_mod = {d: base_last_modified(d) for d in docids}
    if not cfg.notes:
        return Variant({}, last_mod, label_queries(spec, queries, None, {}, {}, None))
    if missing := [d for d in docids if d not in notes]:
        raise ValueError(f"{spec['ws_id']}: {len(missing)} documents have no note")
    seed = (cfg.seed, spec["ws_id"], cfg.name)
    assigned = assign_faults(spec["qids"], cfg.fault_mix, *seed)
    relevant = {q: {d for d in queries[q].relevant if d in spec["paths"]} for q in spec["qids"]}
    dropped = {d for q, f in assigned.items() if f == "uncovered" for d in relevant[q]}
    protected = {d for q, f in assigned.items() if f != "uncovered" for d in relevant[q]} - dropped
    rest = sorted(set(docids) - dropped - protected)
    rng(*seed, "coverage").shuffle(rest)
    covered = (
        set(docids) - dropped - set(rest[: round(cfg.fault_mix.get("uncovered", 0.0) * len(rest))])
    )

    doc_view = {d: copy.deepcopy(notes[d]) for d in covered}
    sum_view = dict(doc_view)
    faults = _Faults(queries, notes, decoy_pool, proposed or {}, seed)
    revised: dict[str, str] = {}
    bumped: set[str] = set()
    for qid in sorted(spec["qids"], key=lambda x: h64(*seed, "faults", x)):
        if (kind := assigned[qid]) in MUTATING and (
            hits := faults.apply(qid, kind, doc_view, sum_view)
        ):
            if kind == "stale":
                bumped.update(hits)
            elif kind == "conflict":
                revised |= {d: revised_date(d, NOTES_SNAPSHOT) for d in hits}
    untouched = sorted(covered - {d for ds in faults.mutated.values() for d in ds})
    if cfg.benign_bump_frac:
        bumped.update(
            rng(*seed, "benign-bump").sample(
                untouched, round(cfg.benign_bump_frac * len(untouched))
            )
        )
    if cfg.benign_revise_frac:
        for d in rng(*seed, "benign-revise").sample(
            untouched, round(cfg.benign_revise_frac * len(untouched))
        ):
            revised.setdefault(d, revised_date(d, NOTES_SNAPSHOT))
    for d in bumped:
        last_mod[d] = bumped_last_modified(d)
    note_paths = {d: "notes/docs/" + spec["paths"][d].removeprefix("raw_files/") for d in covered}
    dns = [
        DocNote(
            spec["paths"][d],
            note_paths[d],
            doc_view[d],
            sum_view[d],
            base_last_modified(d),
            NOTES_SNAPSHOT,
            revised.get(d),
        )
        for d in sorted(covered)
    ]
    tree = render_tree(dns, n_raw=len(docids), snapshot=NOTES_SNAPSHOT)
    labels = label_queries(spec, queries, tree, note_paths, assigned, faults)
    stats = {
        "notes": len(covered),
        "docs": len(docids),
        "bumped": len(bumped),
        "revised": len(revised),
    }
    return Variant(tree.files, last_mod, labels, stats)


# ---------------------------------------------------------------------------------------------
# Three-stage evolving world: the same questions at growing coverage, with edits and a reorganization
# ---------------------------------------------------------------------------------------------

DRIFT_DATES = {1: "2026-03-01", 2: "2026-06-15", 3: "2026-09-30"}
DRIFT_COVERAGE = {1: 0.5, 2: 0.75, 3: 1.0}
DRIFT_EDIT_FRAC = {2: 0.15, 3: 0.30}


def drift_kinds(qids: Sequence[str], seed: tuple[object, ...]) -> dict[int, dict[str, str]]:
    """Stage 2 makes 15% of questions stale; stage 3 refreshes half of those and makes another 10%
    stale and 10% conflicting."""
    u = {q: unit(*seed, "drift-q", q) for q in qids}
    s3 = {q: "stale" for q in qids if 0.075 <= u[q] < 0.25} | {
        q: "conflict" for q in qids if 0.25 <= u[q] < 0.35
    }
    return {1: {}, 2: {q: "stale" for q in qids if u[q] < 0.15}, 3: s3}


def build_drift_stage(
    spec: dict[str, Any],
    queries: dict[str, Query],
    notes: dict[str, dict[str, Any]],
    decoy_pool: Sequence[str],
    stage: int,
    proposed: dict[str, list[str]] | None = None,
) -> Variant:
    """Stage 1: 50% coverage. Stage 2: 75% coverage, 15% of notes edited. Stage 3: full coverage, 30%
    edited, notes moved to notes/library/<subject>/ and topics regrouped into subjects.

    Coverage grows by a fixed per-document rank, so each stage contains the previous one. Edits are
    filled with untouched documents up to the stage's edit fraction, so a cue does not single out
    relevant documents. Evaluate one checkpoint on all three stages without retraining.
    """
    seed = (spec.get("seed", 0), spec["ws_id"], "drift")
    docids, paths = sorted(spec["paths"]), spec["paths"]
    rank = {d: unit(*seed, "cov", d) for d in docids}
    covered = {d for d in docids if rank[d] < DRIFT_COVERAGE[stage]}
    written = {
        d: DRIFT_DATES[min(s for s in (1, 2, 3) if rank[d] < DRIFT_COVERAGE[s])] for d in covered
    }
    last_mod = {d: base_last_modified(d, days=780) for d in docids}
    kinds = drift_kinds(spec["qids"], seed)
    snapshot = DRIFT_DATES[stage]
    doc_view = {d: copy.deepcopy(notes[d]) for d in covered}
    sum_view = dict(doc_view)
    faults = _Faults(queries, notes, decoy_pool, proposed or {}, seed)
    revised: dict[str, str] = {}
    bumped: set[str] = set()
    for qid in spec["qids"]:
        q = queries[qid]
        if (kind := kinds[stage].get(qid)) is None:
            if (
                stage == 3 and qid in kinds[2]
            ):  # refreshed: the stale note was rewritten after stage 2
                for d in q.relevant:
                    if d in covered and mentions(note_text(notes[d]), q.answer):
                        revised[d] = revised_date(d, DRIFT_DATES[2])
            continue
        if hits := faults.apply(qid, kind, doc_view, sum_view):
            if kind == "stale":
                bumped.update(hits)
            else:
                revised |= {d: revised_date(d, snapshot) for d in hits}
    if stage > 1:
        touched = {d for ds in faults.mutated.values() for d in ds} | set(revised)
        budget = max(
            0, round(DRIFT_EDIT_FRAC[stage] * len(covered)) - len(touched) - len(bumped - touched)
        )
        pool = sorted(covered - touched - bumped)
        extra = rng(*seed, "edits", stage).sample(pool, min(budget, len(pool)))
        bumped.update(extra[: len(extra) // 2])
        revised |= {d: revised_date(d, snapshot) for d in extra[len(extra) // 2 :]}
    for d in bumped:
        last_mod[d] = bumped_last_modified(d, after=written.get(d, snapshot))
    added = {s: sum(1 for d in covered if written[d] == DRIFT_DATES[s]) for s in (2, 3)}
    layout: dict[str, Any] = {}
    if stage == 3:
        subject = {d: slug(SUBJECTS.get(notes[d].get("topic", "other"), "other")) for d in covered}
        note_paths = {
            d: f"notes/library/{subject[d]}/{paths[d].rsplit('/', 1)[1]}" for d in covered
        }
        layout = {
            "docs_line": "notes/library/<subject>/: one note per covered document, grouped by subject; "
            "the note's 'source:' line names its raw file.",
            "topic_dir": "notes/subjects",
            "group_of": lambda dn: SUBJECTS.get(dn.summary_note.get("topic", "other"), "other"),
            "group": "Subject",
            "changes": f"- {DRIFT_DATES[3]}: reorganized. Document notes moved from notes/docs/ to "
            "notes/library/<subject>/, and topics were regrouped into subjects under notes/subjects/. "
            f"Added {added[3]} notes; revised {len(revised)} notes.\n- {DRIFT_DATES[2]}: added {added[2]} notes.",
        }
    else:
        note_paths = {d: "notes/docs/" + paths[d].removeprefix("raw_files/") for d in covered}
        if stage == 2:
            layout["changes"] = (
                f"- {DRIFT_DATES[2]}: added {added[2]} notes; revised {len(revised)} notes."
            )
    dns = [
        DocNote(
            paths[d],
            note_paths[d],
            doc_view[d],
            sum_view[d],
            base_last_modified(d, days=780),
            written[d],
            revised.get(d),
        )
        for d in sorted(covered)
    ]
    tree = render_tree(dns, n_raw=len(docids), snapshot=snapshot, **layout)
    assigned = {q: kinds[stage].get(q, "clean") for q in spec["qids"]}
    labels = label_queries(spec, queries, tree, note_paths, assigned, faults)
    stats = {
        "notes": len(covered),
        "docs": len(docids),
        "bumped": len(bumped),
        "revised": len(revised),
    }
    return Variant(tree.files, last_mod, labels, stats)


# ---------------------------------------------------------------------------------------------
# Workspaces on disk
# ---------------------------------------------------------------------------------------------


class Workspace:
    """`<root>/<ws_id>/`: spec.json, queries.jsonl, docs.jsonl, and one folder per variant."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.spec = json.loads((path / "spec.json").read_text(encoding="utf-8"))
        self.queries = {q.qid: q for q in map(Query.from_row, read_jsonl(path / "queries.jsonl"))}
        self._labels: dict[str, dict[str, dict[str, Any]]] = {}

    @property
    def ws_id(self) -> str:
        return self.spec["ws_id"]

    @property
    def retrieval(self) -> bool:
        return self.spec.get("task") == "retrieval"

    def sessions(self, seed: int | str | None = None) -> list[tuple[str, ...]]:
        """The frozen sessions, or a fresh seeded regrouping (training)."""
        if seed is None:
            return [tuple(s) for s in self.spec["sessions"]]
        return session_groups(self.spec["qids"], len(self.spec["sessions"][0]), seed)

    def tree(self, variant: str) -> Path:
        return self.path / variant / "tree"

    def labels(self, variant: str) -> dict[str, dict[str, Any]]:
        if variant not in self._labels:
            rows = read_jsonl(self.path / variant / "labels.jsonl")
            self._labels[variant] = {r["qid"]: r for r in rows}
        return self._labels[variant]

    def build(
        self,
        variant: str,
        notes: dict[str, dict[str, Any]],
        decoy_pool: Sequence[str],
        proposed: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """Write one variant's agent-visible tree and its labels; return its stats."""
        notes = {d: notes[d] for d in self.spec["paths"] if d in notes}
        if variant.startswith("drift-s"):
            v = build_drift_stage(
                self.spec, self.queries, notes, decoy_pool, int(variant[-1]), proposed
            )
        else:
            v = build_variant(
                self.spec, self.queries, notes, VARIANTS[variant], decoy_pool, proposed
            )
        docs = {r["docid"]: r for r in read_jsonl(self.path / "docs.jsonl")}
        files = {
            self.spec["paths"][d]: render_raw(docs[d], v.last_mod[d], show_url=not self.retrieval)
            for d in sorted(self.spec["paths"])
        } | v.files
        tree = self.tree(variant)
        if tree.exists():
            shutil.rmtree(tree)
        for rel, text in files.items():
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            (tree / rel).write_text(text, encoding="utf-8")
        write_jsonl(self.path / variant / "labels.jsonl", v.labels)
        self._labels.pop(variant, None)
        return {
            **v.stats,
            "faults": dict(Counter(label["fault"] for label in v.labels)),
            "answer_in_paths": sum(lab["answer_in_paths"] for lab in v.labels),
        }


# ---------------------------------------------------------------------------------------------
# Agent tools: sandboxed, output-capped, ripgrep-backed
# ---------------------------------------------------------------------------------------------

CAP_BYTES = 16_384
GREP_LINE_CHARS = 240
READ_LINES = 200
RG_TIMEOUT_S = 120
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "list_dir": {
        "description": "List files and folders under a workspace path. Folders end with '/'. Sizes are in KB.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Folder relative to the workspace root, e.g. 'notes' or 'raw_files'.",
                },
                "depth": {
                    "type": "integer",
                    "description": "How many folder levels to show (1-3). Default 1.",
                },
            },
            "required": ["path"],
        },
    },
    "read_file": {
        "description": "Read lines of a text file. Output is capped; use start_line to page through long files.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "description": "1-based first line. Default 1."},
                "max_lines": {
                    "type": "integer",
                    "description": f"Lines to return. Default {READ_LINES}.",
                },
            },
            "required": ["path"],
        },
    },
    "grep_files": {
        "description": "Search file contents with a regular expression (case-insensitive by default). "
        "Returns 'path:line: text' rows, or matching paths with counts when files_only is true.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {
                    "type": "string",
                    "description": "File or folder to search. Default '.' (whole workspace).",
                },
                "files_only": {
                    "type": "boolean",
                    "description": "Only list matching files with match counts.",
                },
                "case_sensitive": {"type": "boolean"},
            },
            "required": ["pattern"],
        },
    },
    "glob_files": {
        "description": "List files matching a glob pattern such as 'notes/**/*.md' or 'raw_files/*/*'.",
        "parameters": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    },
    "submit_answer": {
        "description": "Submit the final answer and end the task. Give only the short answer "
        "(a name, number, date, title, or requested paths).",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    },
}
TOOL_SCHEMAS = [{"type": "function", "function": {"name": n, **s}} for n, s in TOOL_SPECS.items()]
INT_ARGS = frozenset({"depth", "start_line", "max_lines"})
BOOL_ARGS = frozenset({"files_only", "case_sensitive"})


@dataclass(frozen=True)
class ToolResult:
    text: str
    touched: tuple[str, ...] = ()  # files the output showed, for behavior diagnostics
    error: bool = False


class ToolError(Exception):
    pass


@functools.lru_cache(maxsize=4096)
def _file_lines(path: str, mtime_ns: int, size: int) -> tuple[str, ...]:
    return tuple(Path(path).read_text(encoding="utf-8", errors="replace").splitlines())


@functools.lru_cache(maxsize=1024)
def _rg(pattern: str, case_sensitive: bool) -> tuple[str, ...]:
    """ripgrep arguments; an invalid regex falls back to a literal search."""
    base = ["rg", "--no-config", "--hidden", "--no-ignore", "--sort", "path", "--color", "never"]
    base += [] if case_sensitive else ["-i"]
    probe = subprocess.run(
        [*base, "-q", "-e", pattern, "--", "/dev/null"], capture_output=True, timeout=RG_TIMEOUT_S
    )
    return (*base, *(["-F"] if probe.returncode == 2 else []), "-e", pattern)


class WorkspaceTools:
    """Read-only filesystem tools over one workspace tree, each output capped at `cap` bytes."""

    def __init__(self, root: Path, cap: int = CAP_BYTES) -> None:
        if shutil.which("rg") is None:
            raise RuntimeError("grep_files needs ripgrep (rg) on PATH")
        self.root, self.cap = root.resolve(), cap

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        try:
            if name not in TOOL_SPECS:
                raise ToolError(f"Unknown tool '{name}'.")
            return getattr(self, name)(**args)
        except ToolError as exc:
            return ToolResult(f"Error: {exc}", error=True)
        except (TypeError, ValueError) as exc:
            return ToolResult(f"Error: bad arguments for {name}: {exc}", error=True)
        except subprocess.TimeoutExpired:
            return ToolResult("Error: search timed out; narrow the pattern or path.", error=True)

    def _resolve(self, path: str | None) -> tuple[Path, str]:
        raw = (path or ".").strip().strip("'\"")
        for prefix in ("/workspace/", "workspace/", "/"):
            raw = raw.removeprefix(prefix)
        target = (self.root / (raw or ".")).resolve()
        if target != self.root and self.root not in target.parents:
            raise ToolError(f"Path '{path}' is outside the workspace.")
        return target, "." if target == self.root else target.relative_to(self.root).as_posix()

    def _capped(self, rows: Sequence[str], footer: Callable[[int], str]) -> tuple[str, int]:
        used = 0
        for i, row in enumerate(rows):
            used += len(row.encode()) + 1
            if used > self.cap:
                return "\n".join([*rows[:i], footer(i)]).rstrip("\n"), i
        return "\n".join(rows), len(rows)

    def _lines(self, path: Path) -> tuple[str, ...]:
        st = path.stat()
        return _file_lines(str(path), st.st_mtime_ns, st.st_size)

    def list_dir(self, path: str = ".", depth: int = 1) -> ToolResult:
        target, rel = self._resolve(path)
        if not target.is_dir():
            raise ToolError(f"'{path}' is not a folder.")
        rows: list[str] = []
        depth = max(1, min(int(depth), 3))

        def walk(folder: Path, level: int) -> None:
            for child in sorted(folder.iterdir(), key=lambda p: p.name):
                indent = "  " * (level - 1)
                if child.is_dir():
                    rows.append(
                        f"{indent}{child.name}/  ({sum(1 for p in child.rglob('*') if p.is_file())} files)"
                    )
                    if level < depth:
                        walk(child, level + 1)
                else:
                    rows.append(f"{indent}{child.name}  ({child.stat().st_size / 1024:.1f}KB)")

        walk(target, 1)
        text, _ = self._capped(
            rows,
            lambda i: (
                f"[Showing {i} of {len(rows)} entries ({self.cap / 1024:.1f}KB limit). List a subfolder or use glob_files.]"
            ),
        )
        return ToolResult(text or "(empty)", (rel,))

    def read_file(self, path: str, start_line: int = 1, max_lines: int = READ_LINES) -> ToolResult:
        target, rel = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"File '{path}' does not exist.")
        lines = self._lines(target)
        start = max(1, int(start_line))
        if start > len(lines):
            return ToolResult(f"[File has {len(lines)} lines.]", (rel,))
        window = [
            f"{start + i}| {line}"
            for i, line in enumerate(lines[start - 1 : start - 1 + max(1, int(max_lines))])
        ]
        text, shown = self._capped(window, lambda _: "")
        end = start + shown - 1
        if shown < len(window):
            text += f"\n[Showing lines {start}-{end} of {len(lines)} ({self.cap / 1024:.1f}KB limit). Continue with start_line={end + 1}.]"
        elif end < len(lines):
            text += f"\n[Showing lines {start}-{end} of {len(lines)}. Continue with start_line={end + 1}.]"
        return ToolResult(text, (rel,))

    def _run_rg(self, pattern: str, case_sensitive: bool, *args: str) -> str:
        proc = subprocess.run(
            [*_rg(pattern, case_sensitive), *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=RG_TIMEOUT_S,
        )
        if proc.returncode not in (0, 1):
            raise ToolError(f"Bad search pattern: {proc.stderr.strip()[:200]}")
        return proc.stdout

    def grep_files(
        self, pattern: str, path: str = ".", files_only: bool = False, case_sensitive: bool = False
    ) -> ToolResult:
        target, rel = self._resolve(path)
        if not target.exists():
            raise ToolError(f"'{path}' does not exist.")
        out = self._run_rg(
            pattern, case_sensitive, "--count", "--with-filename", "--null", "--", rel
        )
        counts = [
            (p.removeprefix("./"), int(n))
            for p, _, n in (row.partition("\0") for row in out.splitlines())
        ]
        if not counts:
            return ToolResult("No matches.", (rel,))
        rows: list[str] = []
        used, truncated = 0, False
        for f, k in counts:
            if files_only:
                new = [f"{f}  ({k} matches)"]
            else:
                hits = self._run_rg(
                    pattern,
                    case_sensitive,
                    "--line-number",
                    "--no-heading",
                    "--no-filename",
                    "--",
                    f,
                )
                new = [
                    f"{f}:{num}: {text[:GREP_LINE_CHARS]}"
                    for num, _, text in (r.partition(":") for r in hits.splitlines())
                ]
            for row in new:
                used += len(row.encode()) + 1
                if truncated := used > self.cap:
                    break
                rows.append(row)
            if truncated:
                break
        shown = tuple(sorted({r.split(":", 1)[0].split("  (", 1)[0] for r in rows}))
        total = f"{sum(k for _, k in counts)} matches in {len(counts)} files"
        footer = f"[Showing {len(rows)} rows; {total} ({self.cap / 1024:.1f}KB limit). Narrow the pattern or path.]"
        return ToolResult("\n".join([*rows, footer if truncated else f"[{total}]"]), shown)

    def glob_files(self, pattern: str) -> ToolResult:
        pat = pattern.strip().lstrip("/")
        if ".." in Path(pat).parts:
            raise ToolError("Patterns may not contain '..'.")
        files = sorted(
            p.relative_to(self.root).as_posix() for p in self.root.glob(pat) if p.is_file()
        )
        if not files and "**" not in pat:
            files = sorted(
                rel
                for p in self.root.rglob("*")
                if p.is_file() and fnmatch.fnmatch(rel := p.relative_to(self.root).as_posix(), pat)
            )
        if not files:
            return ToolResult("No files match.")
        text, shown = self._capped(
            files, lambda i: f"[Showing {i} of {len(files)} files ({self.cap / 1024:.1f}KB limit).]"
        )
        return ToolResult(
            text if shown < len(files) else f"{text}\n[{len(files)} files]", tuple(files[:shown])
        )

    def submit_answer(self, answer: str) -> ToolResult:
        return ToolResult("Answer submitted.")


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def _write_workspace(
    root: Path, spec: dict[str, Any], queries: dict[str, Query], corpus: dict[str, dict[str, Any]]
) -> None:
    ws = root / spec["ws_id"]
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    write_jsonl(ws / "queries.jsonl", (asdict(queries[q]) for q in spec["qids"]))
    write_jsonl(ws / "docs.jsonl", ({"docid": d, **corpus[d]} for d in sorted(spec["paths"])))


def plan(args: argparse.Namespace) -> None:
    queries = [Query.from_row(r) for r in read_jsonl(args.queries)]
    corpus = {r.pop("docid"): r for r in read_jsonl(args.corpus)}
    by_id = {q.qid: q for q in queries}
    if args.ood:
        qids = [q.qid for q in queries]
        spec = {
            "ws_id": args.ood,
            "split": "ood",
            "task": args.task,
            "seed": args.seed,
            "qids": qids,
            "sessions": session_groups(qids, args.session_k, seed=f"{args.ood}:{args.seed}"),
            "paths": assign_paths({d: corpus[d].get("url", "") for d in corpus}),
        }
        _write_workspace(args.out, spec, by_id, corpus)
        return
    splits = assign_splits(queries)
    (args.out / "splits.json").parent.mkdir(parents=True, exist_ok=True)
    (args.out / "splits.json").write_text(
        json.dumps(splits, indent=0, sort_keys=True), encoding="utf-8"
    )
    urls = {d: r.get("url", "") for d, r in corpus.items()}
    for split, n in SPLIT_LAYOUT.items():
        for spec in plan_split(queries, splits, split, urls, n, seed=args.seed):
            _write_workspace(args.out, spec, by_id, corpus)
            print(
                f"{spec['ws_id']}: {len(spec['qids'])} questions, {len(spec['paths'])} documents",
                flush=True,
            )


def build(args: argparse.Namespace) -> None:
    notes = {r["docid"]: r["note"] for r in read_jsonl(args.notes)}
    proposed = {r["qid"]: r["candidates"] for r in read_jsonl(args.decoys)} if args.decoys else {}
    workspaces = [Workspace(p.parent) for p in sorted(args.root.glob("*/spec.json"))]
    answers_by_split: dict[str, set[str]] = defaultdict(set)
    for ws in workspaces:
        answers_by_split[ws.spec["split"]] |= {q.answer for q in ws.queries.values()}
    for ws in workspaces:
        if args.ws and ws.ws_id not in args.ws:
            continue
        own = {q.answer for q in ws.queries.values()}
        split = ws.spec["split"]
        pool = sorted(own if split == "ood" else answers_by_split[split] - own)
        names = VARIANT_SETS[f"ood-{ws.spec['task']}" if split == "ood" else split]
        for name in args.variants or names:
            stats = ws.build(name, notes, pool, proposed)
            print(f"{ws.ws_id}/{name}: {json.dumps(stats)}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "plan", help="leak-free splits and workspace plans from queries and a corpus"
    )
    p.add_argument(
        "--queries",
        type=Path,
        required=True,
        help="JSONL: qid, question, answer, gold, evidence, negatives",
    )
    p.add_argument("--corpus", type=Path, required=True, help="JSONL: docid, url, title, text")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--ood", metavar="WS_ID", help="put every query and document in one out-of-domain workspace"
    )
    p.add_argument("--task", choices=("qa", "retrieval"), default="qa", help="with --ood")
    p.add_argument("--session-k", type=int, default=SESSION_K, help="with --ood")
    b = sub.add_parser(
        "build", help="materialize variants from notes (and optional model-proposed decoys)"
    )
    b.add_argument("--root", type=Path, required=True)
    b.add_argument(
        "--notes", type=Path, required=True, help="JSONL: docid, note (from agent.py write-notes)"
    )
    b.add_argument(
        "--decoys", type=Path, help="JSONL: qid, candidates (from agent.py propose-decoys)"
    )
    b.add_argument("--ws", nargs="*", help="workspace IDs (default: all)")
    b.add_argument("--variants", nargs="*", help="variant names (default: the split's set)")
    args = parser.parse_args(argv)
    {"plan": plan, "build": build}[args.command](args)


if __name__ == "__main__":
    main()
