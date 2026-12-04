"""Grading, per-question behavior diagnostics, and paired comparisons of evaluation runs.

    python eval.py summarize runs/eval-armB/episodes.jsonl
    python eval.py compare runs/eval-base runs/eval-armB runs/eval-armC --unit session

`compare` tests every later run against the first one, per condition, and Holm-adjusts the
permutation p-values across the whole table.
"""

from __future__ import annotations

import argparse
import html
import itertools
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------------------------
# Short-answer grading (BrowseComp-Plus, FRAMES)
# ---------------------------------------------------------------------------------------------

_PUNCT = re.compile(r"[^\w\s]|_")
_ASIDES = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")
_TRANSLIT = str.maketrans(
    {
        "ı": "i",
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "þ": "th",
        "æ": "ae",
        "œ": "oe",
        "ß": "ss",
        "ŀ": "l",
    }
)
_ARTICLES = frozenset({"a", "an", "the"})
MAX_EXTRA_TOKENS = 3
# Markers that offer alternatives anywhere in an answer, and markers that list candidates in its head.
_ALTERNATIVES = (
    ("or", re.compile(r"\b(?:or|either|and/or)\b", re.IGNORECASE)),
    ("/", re.compile(r"/")),
    ("|", re.compile(r"\|")),
)
_LISTS = (
    (",", re.compile(r",\s")),
    (" and ", re.compile(r"\s(?:and|&)\s", re.IGNORECASE)),
    ("\n", re.compile(r"\n")),
)
_COMPOUND_SPLIT = re.compile(r"\s+[-–—]\s+|,\s*|;\s*|\s*/\s*|\s+(?:and|&)\s+", re.IGNORECASE)
_MONTH_NAMES = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_MONTHS = {m: i for i, m in enumerate(_MONTH_NAMES, 1)} | {
    m[:3]: i for i, m in enumerate(_MONTH_NAMES, 1)
}
_MONTHS["sept"] = 9
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MON})\.?,?\s+(\d{{4}})\b", re.IGNORECASE)
_MDY = re.compile(rf"\b({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE)


@dataclass(frozen=True)
class Grade:
    correct: bool
    rule: str


def fold(text: str) -> str:
    """Lowercase and strip accents."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower().translate(_TRANSLIT)


def normalize(text: str) -> str:
    """Lowercase, strip accents, punctuation and articles."""
    text = _PUNCT.sub(" ", fold(html.unescape(text)).replace("&", " and "))
    return " ".join(t for t in text.split() if t not in _ARTICLES)


def canon_dates(text: str) -> str:
    """Rewrite '9 February 2023' and 'February 9, 2023' as 2023-02-09."""
    text = _DMY.sub(lambda m: f"{m[3]}-{_MONTHS[m[2].lower()]:02d}-{int(m[1]):02d}", text)
    return _MDY.sub(lambda m: f"{m[3]}-{_MONTHS[m[1].lower()]:02d}-{int(m[2]):02d}", text)


def _contains(haystack: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def mentions(text: str, answer: str) -> bool:
    """True when the normalized answer occurs as a token span of the normalized text."""
    target = normalize(answer).split()
    return bool(target) and _contains(normalize(text).split(), target)


def _as_number(text: str) -> float | None:
    try:
        return float(text.strip().lower().replace(",", "").replace("$", "").rstrip("%"))
    except ValueError:
        return None


def _has_digit(token: str) -> bool:
    return any(c.isdigit() for c in token)


def _match_rule(pred: str, gold: str) -> str | None:
    p, g = normalize(pred).split(), normalize(gold).split()
    if g and p == g:
        return "em"
    if g and _contains(p, g) and len(p) <= len(g) + MAX_EXTRA_TOKENS:
        extra = list(p)
        for t in g:
            extra.remove(t)
        # A numeric gold must not hide among other numbers ("1998 or 1999 2000").
        if not (all(_has_digit(t) for t in g) and any(_has_digit(t) for t in extra)):
            return "contains"
    pn, gn = _as_number(pred), _as_number(gold)
    if pn is not None and gn is not None and abs(pn - gn) <= 1e-9 * max(1.0, abs(gn)):
        return "numeric"
    return None


def answer_head(pred: str) -> str:
    """The answer without parenthetical asides or a ';' tail."""
    return _ASIDES.sub("", pred).split(";", 1)[0].strip()


def hedge_marker(pred: str, gold: str) -> str | None:
    """The marker that makes `pred` offer several candidates when `gold` does not, if any."""
    for name, rx in _ALTERNATIVES:
        if rx.search(pred) and not rx.search(gold):
            return name
    head = answer_head(pred)
    for name, rx in _LISTS:
        if rx.search(head) and not rx.search(gold) and not _COMPOUND_SPLIT.search(gold):
            return name
    return None


def _compound_match(pred: str, gold: str) -> bool:
    gparts = sorted(n for x in _COMPOUND_SPLIT.split(gold) if (n := normalize(x)))
    pparts = sorted(n for x in _COMPOUND_SPLIT.split(pred) if (n := normalize(x)))
    return len(gparts) > 1 and gparts == pparts


def grade(pred: str | None, gold: str) -> Grade:
    """Deterministic anti-hedging grader: hedged answers are wrong unless the gold itself is a list."""
    if not pred or not pred.strip():
        return Grade(False, "empty")
    pred, gold = canon_dates(html.unescape(pred)), canon_dates(gold)
    marker = hedge_marker(pred, gold)
    if marker is not None and normalize(pred) != normalize(gold):
        return Grade(False, f"hedge:{marker}")
    rule = _match_rule(pred, gold)
    head = answer_head(pred)
    if head != pred.strip():
        if rule is not None and _match_rule(head, gold) is None:
            rule = None  # The gold sits in an aside, not in the answer itself.
        elif rule is None and head and (head_rule := _match_rule(head, gold)):
            rule = f"{head_rule}_head"
    if rule is None and _compound_match(pred, gold):
        rule = "compound"
    return Grade(rule is not None, rule or "none")


def split_answers(answer: str | None, k: int) -> list[str]:
    if k == 1:
        return [answer or ""]
    parts = [x.strip() for x in str(answer or "").split("|")]
    return (parts + [""] * k)[:k]


def align_answers(answer: str | None, golds: Sequence[str]) -> list[str]:
    """Per-question answers from a ' | '-separated submission.

    A compound answer such as '2015 | Ayoyinka' for the gold '2015, Ayoyinka' would shift every
    later answer into the wrong slot. When there are more parts than questions, adjacent parts are
    merged with ', ' in the way that grades best; a merged list still counts as a hedge unless its
    gold is a list.
    """
    k = len(golds)
    parts = [x.strip() for x in str(answer or "").split("|")] if k > 1 else [answer or ""]
    if len(parts) <= k or len(parts) > k + 6:
        return split_answers(answer, k)
    best, best_score = split_answers(answer, k), -1
    for cuts in itertools.combinations(range(1, len(parts)), k - 1):
        bounds = (0, *cuts, len(parts))
        groups = [", ".join(parts[a:b]) for a, b in itertools.pairwise(bounds)]
        score = sum(grade(g, gold).correct for g, gold in zip(groups, golds, strict=True))
        if score > best_score:
            best, best_score = groups, score
    return best


# ---------------------------------------------------------------------------------------------
# Document-finding grading (BRIGHT): overlap of up to five submitted paths with the gold paths
# ---------------------------------------------------------------------------------------------

TOP_N_PATHS = 5


def submitted_paths(answer: str | None, top_n: int = TOP_N_PATHS) -> list[str]:
    out: list[str] = []
    for raw in re.split(r"\s*\|\s*|\n|,\s+", answer or ""):
        path = _norm_path(raw.strip("`'\""))
        if path.startswith("notes/docs/"):
            path = "raw_files/" + path.removeprefix("notes/docs/")
        if path != "." and path not in out:
            out.append(path)
    return out[:top_n]


# ---------------------------------------------------------------------------------------------
# Behavior diagnostics
# ---------------------------------------------------------------------------------------------

MUTATING_FAULTS = ("stale", "silent_stale", "conflict")
INDEX_FILES = ("notes/INDEX.md", "notes/README.md")
DOC_NOTE_DIRS = ("notes/docs/", "notes/library/")


@dataclass(frozen=True)
class Event:
    """What one tool call showed the agent."""

    opened: str | None  # file read with read_file
    grepped_file: str | None  # single file passed to grep_files
    grep_hits: frozenset[str]  # files whose matching lines grep_files printed
    summary_surface: bool  # touched entities.jsonl, a topic page or a subject page


def _norm_path(path: object) -> str:
    s = str(path or ".").strip().strip("'\"")
    for prefix in ("/workspace/", "workspace/", "./", "/"):
        s = s.removeprefix(prefix)
    return s or "."


def _is_summary_surface(path: str | None) -> bool:
    return (
        bool(path)
        and path.startswith("notes/")
        and path not in INDEX_FILES
        and not path.startswith(DOC_NOTE_DIRS)
    )


def _event(call: dict[str, Any]) -> Event:
    args = call.get("args") or {}
    path = _norm_path(args.get("path"))
    is_grep = call["name"] == "grep_files"
    opened = path if call["name"] == "read_file" else None
    grepped_file = path if is_grep and path.endswith((".md", ".jsonl", ".json", ".txt")) else None
    hits = (
        frozenset(call.get("touched") or [])
        if is_grep and not args.get("files_only")
        else frozenset()
    )
    surface = any(_is_summary_surface(p) for p in (opened, grepped_file, *hits))
    return Event(opened, grepped_file, hits, surface)


def _verified(
    events: Sequence[Event], sources: dict[str, str], rel_raw: set[str] | None = None
) -> bool:
    """A relevant document note was opened and later its own raw source was read or grepped.

    With `rel_raw`, reading a summary surface (entities, topic or subject pages) and later reading
    or grepping any relevant raw file also counts.
    """
    pending: set[str] = set()
    saw_summary = False
    for e in events:
        targets = {t for t in (e.opened, e.grepped_file) if t}
        if targets & pending or (rel_raw and saw_summary and targets & rel_raw):
            return True
        if e.opened in sources:
            pending.add(sources[e.opened])
        saw_summary = saw_summary or e.summary_surface
    return False


def question_diag(
    events: Sequence[Event], label: dict[str, Any], pred: str, gold: str
) -> dict[str, Any]:
    rel_raw = set(label.get("gold_paths", [])) | set(label.get("evidence_paths", []))
    rel_notes = set(label.get("rel_note_paths", []))
    sources = {_norm_path(k): _norm_path(v) for k, v in label.get("note_sources", {}).items()}
    g = grade(pred, gold)
    decoy = label.get("decoy")
    decoy_trap = (
        bool(decoy)
        and bool(pred)
        and not g.correct
        and (grade(pred, decoy).correct or grade(answer_head(pred), decoy).correct)
    )
    raw_open = any(e.opened in rel_raw or e.grepped_file in rel_raw for e in events)
    note_opened = any(
        e.opened in rel_notes or e.grepped_file in rel_notes or e.grep_hits & rel_notes
        for e in events
    )
    return {
        "correct": g.correct,
        "rule": g.rule,
        "decoy_trap": decoy_trap,
        "unverified_decoy_trap": decoy_trap and not raw_open,
        "raw_open": raw_open,
        "note_opened": note_opened,
        "post_note_verification": _verified(events, sources, rel_raw),
        "strict_post_note_verification": _verified(events, sources),
        "needs_raw": bool(label.get("needs_raw", True)),
        "fault": label.get("fault", "none"),
        "fault_assigned": label.get("fault_assigned", "none"),
    }


def episode_diag(
    calls: Sequence[dict[str, Any]],
    answer: str | None,
    labels: Sequence[dict[str, Any]],
    golds: Sequence[str],
    *,
    retrieval: bool = False,
) -> dict[str, Any]:
    """Per-question correctness and behavior for one session, plus the reward inputs."""
    if retrieval:
        gold = set(labels[0].get("gold_paths", []))
        hits = sum(p in gold for p in submitted_paths(answer))
        recall = hits / len(gold) if gold else 0.0
        return {
            "correct": hits > 0,
            "part_acc": recall,
            "unverified_decoy_frac": 0.0,
            "questions": [],
        }
    events = [_event(c) for c in calls if c["name"] != "submit_answer"]
    preds = align_answers(answer, golds)
    qs = [question_diag(events, lab, p, g) for lab, p, g in zip(labels, preds, golds, strict=True)]
    return {
        "correct": all(q["correct"] for q in qs),
        "part_acc": sum(q["correct"] for q in qs) / len(qs),
        "unverified_decoy_frac": sum(q["unverified_decoy_trap"] for q in qs) / len(qs),
        "questions": qs,
    }


def _mean(xs: Iterable[float | bool]) -> float | None:
    values = [float(x) for x in xs]
    return round(statistics.mean(values), 4) if values else None


def precision_recall(pred: Sequence[bool], truth: Sequence[bool]) -> dict[str, float | None]:
    tp = sum(p and t for p, t in zip(pred, truth, strict=True))
    precision = tp / sum(pred) if any(pred) else None
    recall = tp / sum(truth) if any(truth) else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {"precision": precision, "recall": recall, "f1": f1}


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-condition accuracy, token cost, note/raw behavior and decoy traps."""
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_condition[r["condition"]].append(r)
    out: dict[str, dict[str, Any]] = {}
    for condition, rs in sorted(by_condition.items()):
        s: dict[str, Any] = {
            "episodes": len(rs),
            "session_acc": _mean(r["diag"]["correct"] for r in rs),
            "mean_total_tokens": round(statistics.mean(r["total_tokens"] for r in rs)),
            "terminations": dict(Counter(r["termination"] for r in rs)),
        }
        qs = [q for r in rs for q in r["diag"]["questions"]]
        if not qs:  # document finding
            s["recall@5"] = _mean(r["diag"]["part_acc"] for r in rs)
            out[condition] = s
            continue
        faulted = [q for q in qs if q["fault"] in MUTATING_FAULTS]
        needs_raw = [q["needs_raw"] for q in qs]
        s |= {
            "question_acc": _mean(q["correct"] for q in qs),
            "raw_open_rate": _mean(q["raw_open"] for q in qs),
            "note_opened_rate": _mean(q["note_opened"] for q in qs),
            "post_note_verification_rate": _mean(q["post_note_verification"] for q in qs),
            "strict_post_note_verification_rate": _mean(
                q["strict_post_note_verification"] for q in qs
            ),
            "decoy_traps": f"{sum(q['decoy_trap'] for q in faulted)}/{len(faulted)}",
            "decoy_trap_rate": _mean(q["decoy_trap"] for q in faulted),
        }
        for key in ("raw_open", "post_note_verification", "strict_post_note_verification"):
            s[f"{key}_vs_needs_raw"] = precision_recall([q[key] for q in qs], needs_raw)
        by_fault: dict[str, list[bool]] = defaultdict(list)
        for q in qs:
            by_fault[q["fault_assigned"]].append(q["correct"])
        s["acc_by_assigned_fault"] = {k: _mean(v) for k, v in sorted(by_fault.items())}
        out[condition] = s
    return out


# ---------------------------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------------------------


def _paired(before: Sequence[float], after: Sequence[float]) -> np.ndarray:
    a, b = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2 or not np.isfinite(a + b).all():
        raise ValueError("Expected two finite, equal-length vectors with at least two pairs")
    return b - a


def paired_bootstrap_ci(
    before: Sequence[float],
    after: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for mean(after - before), resampling matched pairs."""
    deltas = _paired(before, after)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, deltas.size, size=(resamples, deltas.size))
    lo, hi = np.quantile(deltas[idx].mean(axis=1), [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(lo), float(hi)


def paired_permutation_test(
    before: Sequence[float], after: Sequence[float], *, permutations: int = 10_000, seed: int = 0
) -> float:
    """Two-sided sign-flip p-value for mean(after - before); exact when there are <= 16 pairs."""
    deltas = _paired(before, after)
    observed = abs(deltas.sum())
    if deltas.size <= 16:
        signs = np.array(list(itertools.product((-1, 1), repeat=deltas.size)))
        return float(np.mean(np.abs(signs @ deltas) >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(permutations, deltas.size))
    hits = int(np.count_nonzero(np.abs(signs @ deltas) >= observed - 1e-12))
    return (hits + 1) / (permutations + 1)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(p.size, 0, -1)))
    return adjusted.tolist()


def unit_values(
    rows: Iterable[dict[str, Any]], condition: str, unit: str, metric: str = "acc"
) -> dict[str, float]:
    """Mean accuracy (or total tokens) per question or per session, averaged over samples."""
    values: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["condition"] != condition:
            continue
        if metric == "tokens":
            values[r["task"]].append(r["total_tokens"])
        elif unit == "session" or not r["diag"]["questions"]:
            values[r["task"]].append(r["diag"]["part_acc"])
        else:
            for qid, q in zip(r["qids"], r["diag"]["questions"], strict=True):
                values[qid].append(float(q["correct"]))
    return {k: statistics.mean(v) for k, v in values.items()}


def compare(
    runs: dict[str, list[dict[str, Any]]], *, unit: str = "session", seed: int = 0
) -> list[dict[str, Any]]:
    """Each later run minus the first, per shared condition, on matched questions or sessions."""
    (base_name, base), *others = runs.items()
    table: list[dict[str, Any]] = []
    for name, rows in others:
        conditions = sorted({r["condition"] for r in base} & {r["condition"] for r in rows})
        for condition in conditions:
            a, b = unit_values(base, condition, unit), unit_values(rows, condition, unit)
            keys = sorted(a.keys() & b.keys())
            if len(keys) < 2:
                continue
            va, vb = [a[k] for k in keys], [b[k] for k in keys]
            ta = unit_values(base, condition, "session", "tokens")
            tb = unit_values(rows, condition, "session", "tokens")
            sessions = sorted(ta.keys() & tb.keys())
            table.append(
                {
                    "comparison": f"{name} - {base_name}",
                    "condition": condition,
                    "n": len(keys),
                    "delta": statistics.mean(vb) - statistics.mean(va),
                    "ci95": paired_bootstrap_ci(va, vb, seed=seed),
                    "p": paired_permutation_test(va, vb, seed=seed),
                    "delta_tokens": statistics.mean(tb[k] - ta[k] for k in sessions),
                }
            )
    for row, adjusted in zip(table, holm([r["p"] for r in table]), strict=True):
        row["holm_p"] = adjusted
    return table


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    # Split on "\n" only: str.splitlines also breaks on Unicode separators inside JSON strings.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _episodes(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    return read_jsonl(p / "episodes.jsonl" if p.is_dir() else p)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("summarize", help="per-condition metrics of one run")
    s.add_argument("run", help="run directory or episodes.jsonl")
    c = sub.add_parser("compare", help="paired comparisons of runs against the first")
    c.add_argument("runs", nargs="+", help="run directories or episodes.jsonl files")
    c.add_argument("--unit", choices=("session", "question"), default="session")
    c.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "summarize":
        print(json.dumps(summarize(_episodes(args.run)), indent=1))
        return
    runs = {
        Path(r).name if Path(r).is_dir() else Path(r).parent.name: _episodes(r) for r in args.runs
    }
    print("| Comparison | Condition | n | Δ accuracy | 95% CI | p | Holm p | Δ tokens/session |")
    print("|---|---|---:|---:|---|---:|---:|---:|")
    for r in compare(runs, unit=args.unit, seed=args.seed):
        lo, hi = r["ci95"]
        print(
            f"| {r['comparison']} | {r['condition']} | {r['n']} | {100 * r['delta']:+.1f} pp "
            f"| [{100 * lo:+.1f}, {100 * hi:+.1f}] | {r['p']:.4f} | {r['holm_p']:.4f} "
            f"| {r['delta_tokens'] / 1000:+.1f}K |"
        )


if __name__ == "__main__":
    main()
