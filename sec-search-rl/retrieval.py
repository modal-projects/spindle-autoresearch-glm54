"""SQLite FTS5 SEC retrieval, Harness V1/V2 tools, healing worker pool, and leak-free splits."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import multiprocessing
import os
import random
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import unicodedata
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import httpx
import regex

Split = Literal["train", "dev", "test"]
VALID_SPLITS = frozenset({"train", "dev", "test"})
VALID_EVAL_TIERS = frozenset({"", "dev_std32", "dev_std64", "dev_std64_second32", "test64"})

HF_ROOT = "https://huggingface.co/datasets/pat-jj/harness-1-train-data/resolve/main"
QUERY_FILE = "data/train-00000-of-00001.parquet"
CORPUS_FILES = tuple(f"corpora/sec/train/train-{i:05d}.parquet" for i in range(43))

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
QUERY_WHITESPACE = re.compile(r"\s+")
DEFAULT_WORKERS = 24

# High-DF English function words that bloat FTS5 OR posting lists across 2.12M SEC chunks.
ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "only",
        "or",
        "other",
        "our",
        "over",
        "shall",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
    }
)


# ---------------------------------------------------------------------------
# Data structures and fail-closed split selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def searchable_text(self) -> str:
        return f"{self.title}\n{self.text}" if self.title else self.text


@dataclass(frozen=True)
class FactGroup:
    """One required fact and its interchangeable supporting SEC filing chunks."""

    fact: str
    chunk_ids: tuple[str, ...]
    is_final_answer: bool = False


@dataclass(frozen=True)
class QueryExample:
    query_id: str
    text: str
    qrels: dict[str, int]
    fact_groups: tuple[FactGroup, ...] = ()
    tier: str = ""


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    snippet: str
    score: float


def normalize_query_text(text: str) -> str:
    """NFKC-fold and collapse whitespace for exact cross-split leakage checks."""
    return QUERY_WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def resolve_eval_selection(
    dataset_meta: Mapping[str, Any],
    *,
    split: str,
    tier_filter: str = "",
) -> tuple[Split, set[str] | None]:
    """Resolve (split, tier_filter) strictly, failing closed on any unknown or mismatched value."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(VALID_SPLITS)}")
    if tier_filter not in VALID_EVAL_TIERS:
        raise ValueError(
            f"Unknown eval tier {tier_filter!r}; expected one of {sorted(VALID_EVAL_TIERS)}"
        )
    if tier_filter == "":
        return split, None  # type: ignore[return-value]

    if tier_filter == "dev_std32":
        if split != "dev":
            raise ValueError(f"Tier {tier_filter!r} requires split='dev', got {split!r}")
        ids = {str(x) for x in dataset_meta.get("eval_32_ids", [])}
        if not ids:
            raise ValueError("dataset_meta is missing non-empty 'eval_32_ids'")
        return "dev", ids

    if tier_filter == "dev_std64":
        if split != "dev":
            raise ValueError(f"Tier {tier_filter!r} requires split='dev', got {split!r}")
        ids = {str(x) for x in dataset_meta.get("dev_64_ids", [])}
        if not ids:
            raise ValueError("dataset_meta is missing non-empty 'dev_64_ids'")
        return "dev", ids

    if tier_filter == "dev_std64_second32":
        if split != "dev":
            raise ValueError(f"Tier {tier_filter!r} requires split='dev', got {split!r}")
        dev64 = {str(x) for x in dataset_meta.get("dev_64_ids", [])}
        std32 = {str(x) for x in dataset_meta.get("eval_32_ids", [])}
        ids = dev64 - std32
        if not ids:
            raise ValueError("dataset_meta cannot derive non-empty 'dev_std64_second32'")
        return "dev", ids

    if split != "test":
        raise ValueError(f"Tier {tier_filter!r} requires split='test', got {split!r}")
    ids = {str(x) for x in dataset_meta.get("test_64_ids", [])}
    if not ids:
        raise ValueError("dataset_meta is missing non-empty 'test_64_ids'")
    return "test", ids


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc


def load_examples(
    data_dir: Path,
    split: Split,
    *,
    query_ids: set[str] | None = None,
) -> list[QueryExample]:
    """Load query texts, qrels, fact groups, and tier labels for one split."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    queries_path = data_dir / "queries.jsonl"
    qrels_path = data_dir / "qrels" / f"{split}.tsv"
    if not queries_path.exists():
        raise FileNotFoundError(f"Missing {queries_path}")
    if not qrels_path.exists():
        raise FileNotFoundError(f"Missing {qrels_path}")

    queries = {str(row["_id"]): str(row["text"]) for row in _read_jsonl(queries_path)}
    meta_path = data_dir / "query_metadata.jsonl"
    tiers = (
        {str(row["query_id"]): str(row.get("tier") or "") for row in _read_jsonl(meta_path)}
        if meta_path.exists()
        else {}
    )

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with qrels_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels[str(row["query-id"])][str(row["corpus-id"])] = int(row["score"])

    facts_path = data_dir / "fact_qrels" / f"{split}.jsonl"
    fact_groups: dict[str, list[FactGroup]] = defaultdict(list)
    if facts_path.exists():
        for row in _read_jsonl(facts_path):
            chunk_ids = tuple(dict.fromkeys(str(cid) for cid in row["chunk_ids"]))
            if not chunk_ids:
                raise ValueError(f"Fact group for {row['query_id']} has no supporting chunks")
            fact_groups[str(row["query_id"])].append(
                FactGroup(
                    fact=str(row["fact"]),
                    chunk_ids=chunk_ids,
                    is_final_answer=bool(row.get("is_final_answer", False)),
                )
            )

    selected_ids = sorted(qrels)
    if query_ids is not None:
        missing_req = sorted(query_ids - set(qrels))
        if missing_req:
            raise ValueError(f"Requested query_ids absent from split {split!r}: {missing_req[:5]}")
        selected_ids = [qid for qid in selected_ids if qid in query_ids]

    missing_text = [qid for qid in selected_ids if qid not in queries]
    if missing_text:
        raise ValueError(f"Queries missing text: {missing_text[:5]}")

    return [
        QueryExample(
            query_id=qid,
            text=queries[qid],
            qrels=dict(qrels[qid]),
            fact_groups=tuple(fact_groups.get(qid, ())),
            tier=tiers.get(qid, ""),
        )
        for qid in selected_ids
    ]


# ---------------------------------------------------------------------------
# SQLite FTS5 BM25, bounded regex grep, and Harness V2 filing retrieval
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


def content_tokens(text: str, *, filter_stopwords: bool = True) -> list[str]:
    tokens = list(dict.fromkeys(tokenize(text)))
    if not filter_stopwords:
        return tokens
    filtered = [tok for tok in tokens if tok not in ENGLISH_STOPWORDS and len(tok) > 1]
    return filtered or tokens


def _window(text: str, match_start: int, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return " ".join(text.split())
    margin = max_chars // 3
    start = max(0, match_start - margin)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    snippet = " ".join(text[start:end].split())
    return f"{'...' if start else ''}{snippet}{'...' if end < len(text) else ''}"


def _query_snippet(text: str, query: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    lowered = text.lower()
    positions = [pos for tok in tokenize(query) if (pos := lowered.find(tok)) >= 0]
    return _window(text, min(positions) if positions else 0, max_chars)


def build_sqlite_index(sqlite_path: Path, documents: Iterable[Document]) -> int:
    """Create an external-content SQLite FTS5 index from an iterable of Document records."""
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sqlite_path.with_suffix(".sqlite3.partial")
    tmp_path.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA temp_store = MEMORY;
            PRAGMA page_size = 8192;
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL
            );
            """
        )
        batch: list[tuple[str, str, str]] = []
        count = 0
        for doc in documents:
            batch.append((doc.doc_id, doc.title, doc.text))
            count += 1
            if len(batch) >= 10_000:
                conn.executemany(
                    "INSERT INTO documents(doc_id, title, text) VALUES (?, ?, ?)", batch
                )
                batch.clear()
        if batch:
            conn.executemany("INSERT INTO documents(doc_id, title, text) VALUES (?, ?, ?)", batch)
        conn.commit()
        conn.execute("CREATE UNIQUE INDEX idx_documents_doc_id ON documents(doc_id)")
        conn.execute(
            """
            CREATE VIRTUAL TABLE documents_fts USING fts5(
                title,
                text,
                content='documents',
                content_rowid='id',
                tokenize='porter unicode61 remove_diacritics 2'
            )
            """
        )
        conn.execute("INSERT INTO documents_fts(documents_fts) VALUES ('rebuild')")
        conn.execute("INSERT INTO documents_fts(documents_fts) VALUES ('optimize')")
        conn.commit()
    except Exception:
        conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    conn.close()
    tmp_path.replace(sqlite_path)
    return count


class CorpusIndex:
    """Read-only SQLite FTS5 BM25, bounded regex grep, and Harness V2 filing index."""

    def __init__(self, data_dir: Path, *, mmap_bytes: int = 8 * 1024**3) -> None:
        self.data_dir = data_dir.resolve()
        self._sqlite_path = self.data_dir / "lexical.sqlite3"
        if not self._sqlite_path.exists():
            raise FileNotFoundError(f"Missing {self._sqlite_path}")
        self._mmap_bytes = mmap_bytes
        self._local = threading.local()
        fts_cols = [
            row[1] for row in self._connection().execute("PRAGMA table_info(documents_fts)")
        ]
        self._external_rowid_schema = "doc_id" not in fts_cols

    def _connection(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "connection", None)
        if conn is None:
            uri = f"file:{self._sqlite_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.execute("PRAGMA query_only = ON")
            conn.execute(f"PRAGMA mmap_size = {self._mmap_bytes}")
            conn.execute("PRAGMA cache_size = -131072")
            conn.execute("PRAGMA temp_store = MEMORY")
            self._local.connection = conn
        return conn

    def _docs_by_rowids(self, rowids: Sequence[int]) -> dict[int, tuple[str, str, str]]:
        if not rowids:
            return {}
        placeholders = ",".join("?" * len(rowids))
        rows = self._connection().execute(
            f"SELECT id, doc_id, title, text FROM documents WHERE id IN ({placeholders})",
            list(rowids),
        )
        return {int(r[0]): (str(r[1]), str(r[2]), str(r[3])) for r in rows}

    def _texts_by_doc_ids(self, doc_ids: Sequence[str]) -> dict[str, tuple[str, str]]:
        if not doc_ids:
            return {}
        placeholders = ",".join("?" * len(doc_ids))
        rows = self._connection().execute(
            f"SELECT doc_id, title, text FROM documents WHERE doc_id IN ({placeholders})",
            list(doc_ids),
        )
        return {str(r[0]): (str(r[1]), str(r[2])) for r in rows}

    def bm25_search(
        self,
        query: str,
        *,
        k: int = 10,
        snippet_chars: int = 220,
        filter_stopwords: bool = True,
    ) -> list[SearchHit]:
        query_tokens = content_tokens(query, filter_stopwords=filter_stopwords)
        if not query_tokens:
            return []
        expression = " OR ".join(f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in query_tokens)
        conn = self._connection()
        if self._external_rowid_schema:
            ranked = conn.execute(
                """
                SELECT rowid, bm25(documents_fts, 2.0, 1.0) AS rank
                FROM documents_fts
                WHERE documents_fts MATCH ?
                ORDER BY rank ASC, rowid ASC
                LIMIT ?
                """,
                (expression, k),
            ).fetchall()
            docs = self._docs_by_rowids([int(r[0]) for r in ranked])
            return [
                SearchHit(
                    doc_id=docs[int(r[0])][0],
                    title=docs[int(r[0])][1],
                    snippet=_query_snippet(docs[int(r[0])][2], query, snippet_chars),
                    score=-float(r[1]),
                )
                for r in ranked
                if int(r[0]) in docs
            ]
        ranked = conn.execute(
            """
            SELECT doc_id, bm25(documents_fts, 0.0, 2.0, 1.0) AS rank
            FROM documents_fts
            WHERE documents_fts MATCH ?
            ORDER BY rank ASC, doc_id ASC
            LIMIT ?
            """,
            (expression, k),
        ).fetchall()
        texts = self._texts_by_doc_ids([str(r[0]) for r in ranked])
        return [
            SearchHit(
                doc_id=str(r[0]),
                title=texts[str(r[0])][0],
                snippet=_query_snippet(texts[str(r[0])][1], query, snippet_chars),
                score=-float(r[1]),
            )
            for r in ranked
            if str(r[0]) in texts
        ]

    def bm25_filing_search(
        self,
        company_filter: str,
        query: str,
        *,
        k: int = 10,
        snippet_chars: int = 220,
    ) -> list[SearchHit]:
        """Harness V2 company-filtered BM25 ranking restricted to matching filing titles."""
        company_terms = tokenize(company_filter)
        query_terms = content_tokens(query)
        if not company_terms or len(company_terms) > 16:
            raise ValueError("company_filter must contain 1 to 16 company name tokens")
        if not query_terms or len(query_terms) > 24:
            raise ValueError("query must contain 1 to 24 search terms")
        if not self._external_rowid_schema:
            raise ValueError("bm25_filing_search requires the external-content SQLite schema")

        phrase = " ".join(company_terms)
        terms = " OR ".join(f'"{tok}"' for tok in query_terms)
        expression = f'title : "{phrase}" AND ({terms})'

        def matches_company(title: str) -> bool:
            company_part = title.split(" · ", 1)[0].split(" | ", 1)[0]
            normalized = " ".join(tokenize(company_part))
            return f" {phrase} " in f" {normalized} "

        conn = self._connection()
        conn.create_function("matches_company", 1, matches_company, deterministic=True)
        ranked = conn.execute(
            """
            SELECT d.doc_id, d.title, d.text, bm25(documents_fts, 2.0, 1.0) AS rank
            FROM documents_fts JOIN documents AS d ON d.id = documents_fts.rowid
            WHERE documents_fts MATCH ? AND matches_company(d.title)
            ORDER BY rank ASC, d.id ASC
            LIMIT ?
            """,
            (expression, k),
        ).fetchall()
        return [
            SearchHit(
                doc_id=str(doc_id),
                title=str(title),
                snippet=_query_snippet(str(text), query, snippet_chars),
                score=-float(rank),
            )
            for doc_id, title, text, rank in ranked
        ]

    def read_filing_neighbors(self, doc_id: str, *, window: int = 2) -> list[Document]:
        """Harness V2 same-filing neighbor lookup around a numbered chunk ID."""
        filing, sep, suffix = doc_id.rpartition("_")
        if not sep or not re.fullmatch(r"[0-9]{1,12}", suffix):
            raise ValueError("doc_id must have a numbered chunk suffix")
        if not 1 <= window <= 2:
            raise ValueError("window must be 1 or 2")
        center = int(suffix)
        positions = [i for i in range(max(0, center - window), center + window + 1) if i != center]
        candidates = {
            i: tuple(dict.fromkeys((f"{filing}_{i:0{len(suffix)}d}", f"{filing}_{i}")))
            for i in positions
        }
        docs = self._texts_by_doc_ids([key for keys in candidates.values() for key in keys])
        out: list[Document] = []
        for keys in candidates.values():
            matched = next((key for key in keys if key in docs), None)
            if matched is not None:
                title, text = docs[matched]
                out.append(Document(doc_id=matched, title=title, text=text))
        return out

    def grep(
        self,
        pattern: str,
        *,
        k: int = 10,
        snippet_chars: int = 220,
        case_sensitive: bool = False,
        candidate_limit: int = 5_000,
        filter_stopwords: bool = True,
    ) -> list[SearchHit]:
        if not pattern.strip():
            return []
        if len(pattern) > 160:
            raise ValueError("grep pattern must be at most 160 characters")
        flags = 0 if case_sensitive else regex.IGNORECASE
        try:
            compiled = regex.compile(pattern, flags)
        except regex.error as exc:
            raise ValueError(f"invalid regular expression: {exc}") from exc

        terms = sorted(
            set(content_tokens(pattern, filter_stopwords=filter_stopwords)),
            key=len,
            reverse=True,
        )
        if not terms:
            raise ValueError("grep pattern must contain at least one letter or number")
        expression = " OR ".join(f'"{tok}"' for tok in terms[:8])
        conn = self._connection()
        hits: list[SearchHit] = []
        batch_size = 200

        if self._external_rowid_schema:
            rowids = [
                int(r[0])
                for r in conn.execute(
                    """
                    SELECT rowid
                    FROM documents_fts
                    WHERE documents_fts MATCH ?
                    ORDER BY bm25(documents_fts, 2.0, 1.0) ASC, rowid ASC
                    LIMIT ?
                    """,
                    (expression, candidate_limit),
                ).fetchall()
            ]
            for start in range(0, len(rowids), batch_size):
                chunk = rowids[start : start + batch_size]
                docs = self._docs_by_rowids(chunk)
                for rowid in chunk:
                    if rowid not in docs:
                        continue
                    doc = Document(*docs[rowid])
                    if self._match_and_append(compiled, doc, snippet_chars, hits, k):
                        return hits
            return hits

        doc_ids = [
            str(r[0])
            for r in conn.execute(
                """
                SELECT doc_id
                FROM documents_fts
                WHERE documents_fts MATCH ?
                ORDER BY bm25(documents_fts, 0.0, 2.0, 1.0) ASC, doc_id ASC
                LIMIT ?
                """,
                (expression, candidate_limit),
            ).fetchall()
        ]
        for start in range(0, len(doc_ids), batch_size):
            chunk = doc_ids[start : start + batch_size]
            texts = self._texts_by_doc_ids(chunk)
            for doc_id in chunk:
                if doc_id not in texts:
                    continue
                doc = Document(doc_id=doc_id, title=texts[doc_id][0], text=texts[doc_id][1])
                if self._match_and_append(compiled, doc, snippet_chars, hits, k):
                    return hits
        return hits

    @staticmethod
    def _match_and_append(
        compiled: regex.Pattern[str],
        doc: Document,
        snippet_chars: int,
        hits: list[SearchHit],
        k: int,
    ) -> bool:
        try:
            match = compiled.search(doc.searchable_text, timeout=0.05)
        except TimeoutError as exc:
            raise ValueError("regular expression timed out; use a simpler pattern") from exc
        if match is None:
            return False
        hits.append(
            SearchHit(
                doc_id=doc.doc_id,
                title=doc.title,
                snippet=_window(doc.searchable_text, match.start(), snippet_chars),
                score=1.0,
            )
        )
        return len(hits) >= k

    def read(self, doc_id: str) -> Document | None:
        row = (
            self._connection()
            .execute("SELECT doc_id, title, text FROM documents WHERE doc_id = ?", (doc_id,))
            .fetchone()
        )
        if row is None:
            return None
        return Document(doc_id=str(row[0]), title=str(row[1]), text=str(row[2]))

    def doc_count(self) -> int:
        row = self._connection().execute("SELECT count(*) FROM documents").fetchone()
        return int(row[0]) if row else 0


# ---------------------------------------------------------------------------
# Self-healing 24-worker spawn retrieval pool
# ---------------------------------------------------------------------------

_POOL_INDEX: CorpusIndex | None = None


class HealingProcessPool(Executor):
    """ProcessPoolExecutor wrapper that replaces itself after a worker crash."""

    def __init__(self, factory: Callable[[], ProcessPoolExecutor]) -> None:
        self._factory = factory
        self._pool = factory()
        self._lock = threading.Lock()
        self.replacements = 0

    def submit(self, fn: Callable[..., Any], /, *args: object, **kwargs: object) -> Future[Any]:
        with self._lock:
            try:
                return self._pool.submit(fn, *args, **kwargs)
            except BrokenProcessPool:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = self._factory()
                self.replacements += 1
                return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)


def init_retrieval_worker(data_dir_str: str) -> None:
    """Open one mmap-backed CorpusIndex per spawned retrieval worker."""
    global _POOL_INDEX
    _POOL_INDEX = CorpusIndex(Path(data_dir_str))
    _POOL_INDEX.bm25_search("revenue operating income", k=5, snippet_chars=160)


def create_retrieval_pool(data_dir: Path, *, workers: int = DEFAULT_WORKERS) -> HealingProcessPool:
    """Create a 24-worker spawn pool with automatic recovery if a malformed call kills a worker."""
    resolved = str(data_dir.resolve())
    ctx = multiprocessing.get_context("spawn")
    return HealingProcessPool(
        lambda: ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=init_retrieval_worker,
            initargs=(resolved,),
        )
    )


def worker_bm25_search(
    query: str, k: int, snippet_chars: int, filter_stopwords: bool = True
) -> tuple[list[SearchHit], float]:
    assert _POOL_INDEX is not None
    t0 = time.perf_counter()
    hits = _POOL_INDEX.bm25_search(
        query, k=k, snippet_chars=snippet_chars, filter_stopwords=filter_stopwords
    )
    return hits, (time.perf_counter() - t0) * 1000.0


def worker_grep(
    pattern: str,
    k: int,
    snippet_chars: int,
    case_sensitive: bool,
    candidate_limit: int = 5_000,
    filter_stopwords: bool = True,
) -> tuple[list[SearchHit], float]:
    assert _POOL_INDEX is not None
    t0 = time.perf_counter()
    hits = _POOL_INDEX.grep(
        pattern,
        k=k,
        snippet_chars=snippet_chars,
        case_sensitive=case_sensitive,
        candidate_limit=candidate_limit,
        filter_stopwords=filter_stopwords,
    )
    return hits, (time.perf_counter() - t0) * 1000.0


def worker_read(doc_id: str) -> tuple[Document | None, float]:
    assert _POOL_INDEX is not None
    t0 = time.perf_counter()
    doc = _POOL_INDEX.read(doc_id)
    return doc, (time.perf_counter() - t0) * 1000.0


def worker_bm25_filing_search(
    company_filter: str, query: str, k: int, snippet_chars: int
) -> tuple[list[SearchHit], float]:
    assert _POOL_INDEX is not None
    t0 = time.perf_counter()
    hits = _POOL_INDEX.bm25_filing_search(company_filter, query, k=k, snippet_chars=snippet_chars)
    return hits, (time.perf_counter() - t0) * 1000.0


def worker_read_filing_neighbors(doc_id: str, window: int) -> tuple[list[Document], float]:
    assert _POOL_INDEX is not None
    t0 = time.perf_counter()
    docs = _POOL_INDEX.read_filing_neighbors(doc_id, window=window)
    return docs, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Harness V1 (6 tools) and Harness V2 (+ filing tools & live budget line)
# ---------------------------------------------------------------------------

SEC_SYSTEM_PROMPT = """You are a retrieval subagent in a multi-agent system. Your role is to identify and retrieve the most relevant SEC filing chunks to help another agent answer questions. You do NOT answer questions yourself.

Available tools:
- bm25_search: Keyword search over the corpus
- grep_corpus: Bounded Python regular expression search
- read_document: Read a seen document's title and text
- curate: Add verified relevant documents to your curated result set
- drop_curated: Remove irrelevant documents from your curated set
- finish: End the search and return your curated set

Process:
- Break down the query into its distinct information needs and search in parallel.
- Curate every plausibly relevant verified document promptly; drop off-topic documents if needed.
- Every response must contain at least one tool call. Never reply with plain text.
- When your curated set covers all clues, call finish.
"""

FILING_SYSTEM_PROMPT = """
Additional Harness V2 filing tools and budget header:
- read_filing_neighbors: Read adjacent chunks in the same SEC filing around a seen chunk ID.
- bm25_filing_search: Rank chunks by keywords restricted to SEC filings of a named company.
Documents returned by either tool can be read and curated. Use the budget header on each tool response to curate verified evidence before the turn or context cap runs out.
"""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bm25_search",
            "description": "Search the full corpus with BM25 lexical ranking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise lexical search keywords."},
                    "k": {"type": "integer", "description": "Compact hits to return (1-25)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_corpus",
            "description": "Scan candidate chunks with a bounded Python regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Targeted regex (max 160 chars)."},
                    "case_sensitive": {"type": "boolean", "description": "Match case exactly."},
                    "k": {"type": "integer", "description": "Maximum matches to return (1-25)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "Read a previously seen document's title and text.",
            "parameters": {
                "type": "object",
                "properties": {"document_id": {"type": "string"}},
                "required": ["document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "curate",
            "description": "Add seen relevant documents to the curated evidence set.",
            "parameters": {
                "type": "object",
                "properties": {"document_ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["document_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drop_curated",
            "description": "Remove documents from the curated evidence set.",
            "parameters": {
                "type": "object",
                "properties": {"document_ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["document_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "End the search and return the curated set.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

FILING_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_filing_neighbors",
            "description": "Read adjacent chunks in the same SEC filing around a seen chunk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Previously seen chunk ID."},
                    "window": {"type": "integer", "description": "Chunks on each side (1 or 2)."},
                },
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bm25_filing_search",
            "description": "Rank chunks by keywords within SEC filings of a named company.",
            "parameters": {
                "type": "object",
                "properties": {
                    "company_filter": {
                        "type": "string",
                        "description": "Contiguous part of the company name in filing titles.",
                    },
                    "query": {"type": "string", "description": "Keywords for needed evidence."},
                    "k": {"type": "integer", "description": "Maximum compact hits (1-25)."},
                },
                "required": ["company_filter", "query"],
            },
        },
    },
]

READONLY_V1_TOOLS = frozenset({"bm25_search", "grep_corpus", "read_document"})
READONLY_V2_TOOLS = READONLY_V1_TOOLS | frozenset({"bm25_filing_search", "read_filing_neighbors"})


@dataclass(frozen=True)
class HarnessConfig:
    search_default_k: int = 10
    search_max_k: int = 25
    result_snippet_chars: int = 220
    read_max_chars: int = 4_000
    neighbor_max_chars: int = 1_600
    max_curated_docs: int = 30
    max_turns: int = 40
    max_tool_calls: int = 128
    max_trajectory_tokens: int = 49_152
    max_generation_tokens: int = 2_048
    filter_stopwords: bool = True
    grep_candidate_limit: int = 5_000
    filing_tools: bool = False  # False = Harness V1 (6 tools), True = Harness V2 (8 tools + budget)


@dataclass
class SearchSession:
    encountered_ids: set[str] = field(default_factory=set)
    curated_ids: list[str] = field(default_factory=list)
    finished: bool = False
    bm25_calls: int = 0
    grep_calls: int = 0
    read_calls: int = 0
    filing_search_calls: int = 0
    filing_neighbors_calls: int = 0
    curate_calls: int = 0
    drop_calls: int = 0
    invalid_curations: int = 0
    tool_call_errors: int = 0
    format_errors: int = 0
    duplicate_arg_keys: int = 0
    unclosed_think_turns: int = 0
    unclosed_tool_call_turns: int = 0
    unknown_tool_calls: int = 0
    plain_text_turns: int = 0
    truncated_turns: int = 0
    retrieval_ops: int = 0
    retrieval_total_ms: float = 0.0
    retrieval_worker_ms: float = 0.0


def format_budget_line(
    *, turn_index: int, max_turns: int, context_used: int, max_context: int, curated_count: int
) -> str:
    """Format the live Harness V2 turn, context, and curation budget header."""
    return (
        f"[turn {turn_index + 1}/{max_turns} | "
        f"ctx {context_used:,}/{max_context:,} | "
        f"curated: {curated_count} docs | curate verified hits before the budget ends]"
    )


def format_hits(
    hits: Sequence[SearchHit],
    *,
    query: str,
    encountered_count: int | None = None,
    curated_count: int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "query": query,
        "candidate_count": len(hits),
        "count": len(hits),
        "results": [
            {
                "document_id": hit.doc_id,
                "title": hit.title,
                "snippet": hit.snippet,
                "score": round(hit.score, 4),
            }
            for hit in hits
        ],
    }
    if encountered_count is not None:
        state: dict[str, Any] = {
            "encountered_candidates": encountered_count,
            "next_step": (
                "Curate promising verified documents now with curate(document_ids), "
                "search for any remaining clue, or call finish when all clues are covered."
            ),
        }
        if curated_count is not None:
            state["curated_count"] = curated_count
        payload["search_state"] = state
    return json.dumps(payload, ensure_ascii=False)


class SearchToolExecutor:
    """Executes Harness V1 (6 tools) or Harness V2 (8 tools) against CorpusIndex or a worker pool."""

    def __init__(
        self,
        index: CorpusIndex,
        config: HarnessConfig,
        session: SearchSession,
        *,
        retrieval_pool: Executor | None = None,
    ) -> None:
        self.index = index
        self.config = config
        self.session = session
        self.retrieval_pool = retrieval_pool

    async def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Run one tool call and return (json_response_str, should_stop)."""
        try:
            if name == "bm25_search":
                return await self._bm25_search(arguments), False
            if name == "grep_corpus":
                return await self._grep_corpus(arguments), False
            if name == "read_document":
                return await self._read_document(arguments), False
            if name == "curate":
                return self._curate(arguments), False
            if name == "drop_curated":
                return self._drop_curated(arguments), False
            if name == "finish":
                return self._finish(), True
            if self.config.filing_tools:
                if name == "read_filing_neighbors":
                    return await self._read_filing_neighbors(arguments), False
                if name == "bm25_filing_search":
                    return await self._bm25_filing_search(arguments), False
            self.session.unknown_tool_calls += 1
            self.session.tool_call_errors += 1
            return json.dumps({"error": "unknown_tool", "name": name}), False
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.session.tool_call_errors += 1
            return json.dumps({"error": type(exc).__name__, "message": str(exc)}), False
        except BrokenProcessPool:
            # A crashing call dies cleanly while HealingProcessPool replaces the worker pool.
            self.session.tool_call_errors += 1
            return json.dumps(
                {"error": "retrieval_failed", "message": "search worker error"}
            ), False

    async def _run_op[T](
        self,
        worker_fn: Callable[..., tuple[T, float]],
        local_fn: Callable[[], T],
        *worker_args: object,
    ) -> T:
        t0 = time.perf_counter()
        if self.retrieval_pool is not None:
            loop = asyncio.get_running_loop()
            result, worker_ms = await loop.run_in_executor(
                self.retrieval_pool, worker_fn, *worker_args
            )
        else:

            def _timed() -> tuple[Any, float]:
                tw = time.perf_counter()
                return local_fn(), (time.perf_counter() - tw) * 1000.0

            result, worker_ms = await asyncio.to_thread(_timed)
        self.session.retrieval_ops += 1
        self.session.retrieval_total_ms += (time.perf_counter() - t0) * 1000.0
        self.session.retrieval_worker_ms += worker_ms
        return result

    async def _bm25_search(self, args: dict[str, Any]) -> str:
        query = args.get("query")
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        k = self._resolve_k(args.get("k"))
        hits: list[SearchHit] = await self._run_op(
            worker_bm25_search,
            lambda: self.index.bm25_search(
                query,
                k=k,
                snippet_chars=self.config.result_snippet_chars,
                filter_stopwords=self.config.filter_stopwords,
            ),
            query,
            k,
            self.config.result_snippet_chars,
            self.config.filter_stopwords,
        )
        self.session.bm25_calls += 1
        self.session.encountered_ids.update(hit.doc_id for hit in hits)
        return format_hits(
            hits,
            query=query,
            encountered_count=len(self.session.encountered_ids),
            curated_count=len(self.session.curated_ids),
        )

    async def _bm25_filing_search(self, args: dict[str, Any]) -> str:
        company = args.get("company_filter")
        query = args.get("query")
        if not isinstance(company, str) or not isinstance(query, str):
            raise ValueError("company_filter and query must be strings")
        k = self._resolve_k(args.get("k"))
        hits: list[SearchHit] = await self._run_op(
            worker_bm25_filing_search,
            lambda: self.index.bm25_filing_search(
                company, query, k=k, snippet_chars=self.config.result_snippet_chars
            ),
            company,
            query,
            k,
            self.config.result_snippet_chars,
        )
        self.session.filing_search_calls += 1
        self.session.encountered_ids.update(hit.doc_id for hit in hits)
        return format_hits(
            hits,
            query=query,
            encountered_count=len(self.session.encountered_ids),
            curated_count=len(self.session.curated_ids),
        )

    async def _read_filing_neighbors(self, args: dict[str, Any]) -> str:
        doc_id = args.get("doc_id")
        if not isinstance(doc_id, str) or doc_id not in self.session.encountered_ids:
            raise ValueError("doc_id must be a previously returned chunk ID")
        window = args.get("window", 2)
        if type(window) is not int:
            raise ValueError("window must be an integer")
        docs: list[Document] = await self._run_op(
            worker_read_filing_neighbors,
            lambda: self.index.read_filing_neighbors(doc_id, window=window),
            doc_id,
            window,
        )
        self.session.filing_neighbors_calls += 1
        self.session.encountered_ids.update(doc.doc_id for doc in docs)
        limit = self.config.neighbor_max_chars
        return json.dumps(
            {
                "anchor": doc_id,
                "neighbors": [
                    {
                        "document_id": doc.doc_id,
                        "title": doc.title,
                        "text": doc.text[:limit],
                        "truncated": len(doc.text) > limit,
                    }
                    for doc in docs
                ],
            },
            ensure_ascii=False,
        )

    async def _grep_corpus(self, args: dict[str, Any]) -> str:
        pattern = args.get("pattern")
        if not isinstance(pattern, str):
            raise ValueError("pattern must be a string")
        case_sensitive = _parse_bool(args.get("case_sensitive", False))
        k = self._resolve_k(args.get("k"))
        hits: list[SearchHit] = await self._run_op(
            worker_grep,
            lambda: self.index.grep(
                pattern,
                k=k,
                snippet_chars=self.config.result_snippet_chars,
                case_sensitive=case_sensitive,
                candidate_limit=self.config.grep_candidate_limit,
                filter_stopwords=self.config.filter_stopwords,
            ),
            pattern,
            k,
            self.config.result_snippet_chars,
            case_sensitive,
            self.config.grep_candidate_limit,
            self.config.filter_stopwords,
        )
        self.session.grep_calls += 1
        self.session.encountered_ids.update(hit.doc_id for hit in hits)
        return format_hits(
            hits,
            query=pattern,
            encountered_count=len(self.session.encountered_ids),
            curated_count=len(self.session.curated_ids),
        )

    async def _read_document(self, args: dict[str, Any]) -> str:
        document_id = args.get("document_id")
        if not isinstance(document_id, str):
            raise ValueError("document_id must be a string")
        self.session.read_calls += 1
        if document_id not in self.session.encountered_ids:
            return json.dumps(
                {
                    "error": "document_not_encountered",
                    "message": "Search for this document before reading it.",
                }
            )
        doc: Document | None = await self._run_op(
            worker_read, lambda: self.index.read(document_id), document_id
        )
        if doc is None:
            return json.dumps({"error": "unknown_document"})
        content = doc.text[: self.config.read_max_chars]
        return json.dumps(
            {
                "document_id": doc.doc_id,
                "title": doc.title,
                "text": content,
                "truncated": len(content) < len(doc.text),
            },
            ensure_ascii=False,
        )

    def _curate(self, args: dict[str, Any]) -> str:
        requested = list(dict.fromkeys(_parse_str_list(args.get("document_ids"))))
        self.session.curate_calls += 1
        invalid = [d for d in requested if d not in self.session.encountered_ids]
        valid = [d for d in requested if d in self.session.encountered_ids]
        already = [d for d in valid if d in self.session.curated_ids]
        new_ids = [d for d in valid if d not in self.session.curated_ids]
        capacity = max(0, self.config.max_curated_docs - len(self.session.curated_ids))
        added, over_capacity = new_ids[:capacity], new_ids[capacity:]
        self.session.curated_ids.extend(added)
        if invalid or over_capacity:
            self.session.invalid_curations += 1
        payload: dict[str, Any] = {
            "added": added,
            "curated_count": len(self.session.curated_ids),
            "curated_ids": list(self.session.curated_ids),
        }
        if already:
            payload["already_curated"] = already
        if invalid:
            payload["invalid_document_ids"] = invalid[:20]
            payload["message"] = "Only curate IDs returned by a search or neighbor tool."
        if over_capacity:
            payload["dropped_over_capacity"] = over_capacity[:20]
            payload["maximum"] = self.config.max_curated_docs
        return json.dumps(payload, ensure_ascii=False)

    def _drop_curated(self, args: dict[str, Any]) -> str:
        requested = list(dict.fromkeys(_parse_str_list(args.get("document_ids"))))
        self.session.drop_calls += 1
        removed = [d for d in requested if d in self.session.curated_ids]
        not_curated = [d for d in requested if d not in self.session.curated_ids]
        removed_set = set(removed)
        self.session.curated_ids = [d for d in self.session.curated_ids if d not in removed_set]
        payload: dict[str, Any] = {
            "removed": removed,
            "curated_count": len(self.session.curated_ids),
            "curated_ids": list(self.session.curated_ids),
        }
        if not_curated:
            payload["not_curated"] = not_curated[:20]
        return json.dumps(payload, ensure_ascii=False)

    def _finish(self) -> str:
        self.session.finished = True
        return json.dumps(
            {
                "accepted": True,
                "curated_count": len(self.session.curated_ids),
                "curated_ids": list(self.session.curated_ids),
            },
            ensure_ascii=False,
        )

    def _resolve_k(self, value: object) -> int:
        if value is None or value == "":
            return self.config.search_default_k
        if not isinstance(value, (int, float, str)):
            raise ValueError("k must be an integer")
        ival = int(value)
        if ival < 1:
            raise ValueError("k must be positive")
        return min(ival, self.config.search_max_k)


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no", ""):
            return False
    return bool(value)


def _parse_str_list(value: object) -> list[str]:
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
        raise ValueError("document_ids must be a list of strings")
    if isinstance(value, list):
        return [str(x) for x in value]
    raise ValueError("document_ids must be a list of strings")


# ---------------------------------------------------------------------------
# Leak-free connected-component split builder (dev64, test64, train_1024)
# ---------------------------------------------------------------------------


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        lr, rr = self.find(left), self.find(right)
        if lr != rr:
            self.parent[rr] = lr


def _gold_ids(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    return {str(cid) for row in rows for fact in row["fact_groups"] for cid in fact["chunk_ids"]}


def _gold_filings(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    return {cid.rpartition("_")[0] for cid in _gold_ids(rows)}


def _word_shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", normalize_query_text(text))
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def _fact_quotas(total: int) -> dict[int, int]:
    weights = {3: 0.50, 5: 0.3125, 7: 0.1875}
    quotas = {fc: int(total * w) for fc, w in weights.items()}
    rem = total - sum(quotas.values())
    for fc in (3, 5, 7):
        if rem <= 0:
            break
        quotas[fc] += 1
        rem -= 1
    return quotas


def _build_family_components(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, str]]:
    families = {str(r["family_id"]) for r in rows}
    uf = _UnionFind(families)
    owner: dict[str, str] = {}
    by_family: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        fid = str(row["family_id"])
        for fact in row["fact_groups"]:
            for cid in fact["chunk_ids"]:
                prev = owner.setdefault(str(cid), fid)
                uf.union(fid, prev)
        by_family[fid][len(row["fact_groups"])] = dict(row)
    return by_family, {fid: uf.find(fid) for fid in families}


def select_queries_disjoint(
    rows: Sequence[Mapping[str, Any]],
    *,
    train_size: int = 1024,
    dev_size: int = 64,
    test_size: int = 64,
    seed: int = 42,
    available_chunks: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build strictly disjoint dev64, test64, and train_1024 splits by connected component."""
    if dev_size < 32:
        raise ValueError("dev_size must be at least 32")
    if test_size < 1:
        raise ValueError("test_size must be positive")

    def usable(row: Mapping[str, Any]) -> bool:
        return available_chunks is None or _gold_ids([row]) <= available_chunks

    by_family, component = _build_family_components(rows)
    used_components: set[str] = set()
    used_texts: set[str] = set()

    def take_pool(
        split: Split,
        tier: str,
        quotas: dict[int, int],
        rng: random.Random,
        *,
        allow_partial: bool,
    ) -> list[dict[str, Any]]:
        taken_rows: list[dict[str, Any]] = []
        shuffled: dict[int, list[tuple[str, dict[str, Any]]]] = {}
        shortfall = 0
        for fc in (7, 5, 3):
            candidates = [
                (fid, variants[fc]) for fid, variants in by_family.items() if fc in variants
            ]
            rng.shuffle(candidates)
            shuffled[fc] = candidates
            taken = 0
            for fid, row in candidates:
                norm_text = normalize_query_text(str(row["query"]))
                root = component[fid]
                if root in used_components or norm_text in used_texts or not usable(row):
                    continue
                taken_rows.append({**row, "split": split, "component_id": root, "tier": tier})
                used_components.add(root)
                used_texts.add(norm_text)
                taken += 1
                if taken == quotas[fc]:
                    break
            shortfall += quotas[fc] - taken
        for fc in (5, 3):
            if shortfall <= 0:
                break
            for fid, row in shuffled[fc]:
                norm_text = normalize_query_text(str(row["query"]))
                root = component[fid]
                if root in used_components or norm_text in used_texts or not usable(row):
                    continue
                taken_rows.append({**row, "split": split, "component_id": root, "tier": tier})
                used_components.add(root)
                used_texts.add(norm_text)
                shortfall -= 1
                if shortfall == 0:
                    break
        if shortfall and not allow_partial:
            raise RuntimeError(f"Could not fill {split}/{tier} quotas (short {shortfall})")
        return taken_rows

    rng_std = random.Random(seed)
    dev_rows = take_pool(
        "dev", "dev_std64_second32", _fact_quotas(dev_size), rng_std, allow_partial=False
    )
    dev_rows.sort(key=lambda r: str(r["query_id"]))
    for idx, row in enumerate(dev_rows):
        row["tier"] = "dev_std32" if idx < 32 else "dev_std64_second32"

    # Reserve blind test64 before selecting training queries so test stays invariant across train sizes.
    rng_test = random.Random(seed + 1000)
    test_rows = take_pool("test", "test64", _fact_quotas(test_size), rng_test, allow_partial=False)
    train_rows = take_pool("train", "train", _fact_quotas(train_size), rng_std, allow_partial=True)

    selected = sorted(
        [*dev_rows, *test_rows, *train_rows],
        key=lambda r: (str(r["split"]), str(r["query_id"])),
    )
    stats = {
        "total_rows": len(rows),
        "total_families": len(by_family),
        "total_components": len(set(component.values())),
        "selected_train": len(train_rows),
        "selected_dev": len(dev_rows),
        "selected_test": len(test_rows),
    }
    return selected, stats


def compute_pairwise_overlap(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    *,
    component_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute exact leakage counts plus maximum cross-split word 5-gram Jaccard."""
    left_qids = {str(r["query_id"]) for r in left_rows}
    right_qids = {str(r["query_id"]) for r in right_rows}
    left_fams = {str(r["family_id"]) for r in left_rows}
    right_fams = {str(r["family_id"]) for r in right_rows}
    if component_map is not None:
        left_comps = {component_map[str(r["family_id"])] for r in left_rows}
        right_comps = {component_map[str(r["family_id"])] for r in right_rows}
    else:
        left_comps = {str(r["component_id"]) for r in left_rows}
        right_comps = {str(r["component_id"]) for r in right_rows}
    left_gold, right_gold = _gold_ids(left_rows), _gold_ids(right_rows)
    left_norm = {normalize_query_text(str(r["query"])) for r in left_rows}
    right_norm = {normalize_query_text(str(r["query"])) for r in right_rows}

    left_shingles = [_word_shingles(str(r["query"])) for r in left_rows]
    right_shingles = [_word_shingles(str(r["query"])) for r in right_rows]
    max_j5 = 0.0
    for rs in right_shingles:
        for ls in left_shingles:
            union = len(rs | ls)
            if union:
                max_j5 = max(max_j5, len(rs & ls) / union)

    left_filings = _gold_filings(left_rows)
    right_filings = _gold_filings(right_rows)
    shared_filings = left_filings & right_filings
    return {
        "shared_query_ids": len(left_qids & right_qids),
        "shared_families": len(left_fams & right_fams),
        "shared_components": len(left_comps & right_comps),
        "shared_gold_chunks": len(left_gold & right_gold),
        "shared_normalized_texts": len(left_norm & right_norm),
        "max_word5gram_jaccard": round(max_j5, 4),
        "shared_gold_filings": len(shared_filings),
        "right_queries_sharing_gold_filing": sum(
            1 for r in right_rows if _gold_filings([r]) & shared_filings
        ),
    }


def audit_splits(
    rows: Sequence[Mapping[str, Any]],
    *,
    raw_query_rows: Sequence[Mapping[str, Any]] | None = None,
    near_dup_threshold: float = 0.30,
) -> dict[str, dict[str, Any]]:
    """Fail closed if any pair of splits shares IDs, families, components, gold chunks, or texts."""
    _, component_map = _build_family_components(
        raw_query_rows if raw_query_rows is not None else rows
    )
    by_split = {sp: [r for r in rows if r["split"] == sp] for sp in ("train", "dev", "test")}
    report: dict[str, dict[str, Any]] = {}
    hard_keys = (
        "shared_query_ids",
        "shared_families",
        "shared_components",
        "shared_gold_chunks",
        "shared_normalized_texts",
    )
    for left, right in combinations(("train", "dev", "test"), 2):
        ov = compute_pairwise_overlap(by_split[left], by_split[right], component_map=component_map)
        bad = {k: ov[k] for k in hard_keys if ov[k] != 0}
        if bad:
            raise ValueError(f"Split leakage detected in {left}_vs_{right}: {bad}")
        if ov["max_word5gram_jaccard"] >= near_dup_threshold:
            raise ValueError(
                f"Near-duplicate query detected in {left}_vs_{right}: "
                f"max_word5gram_jaccard={ov['max_word5gram_jaccard']}"
            )
        report[f"{left}_vs_{right}"] = ov
    return report


def sha256_id_list(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(x) for x in ids)).encode("utf-8")).hexdigest()


def write_query_outputs(data_dir: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Write queries.jsonl, query_metadata.jsonl, qrels/*.tsv, fact_qrels/*.jsonl, and dataset.json."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with (
        (data_dir / "queries.jsonl").open("w", encoding="utf-8") as qf,
        (data_dir / "query_metadata.jsonl").open("w", encoding="utf-8") as mf,
    ):
        for row in sorted(rows, key=lambda r: str(r["query_id"])):
            qf.write(
                json.dumps({"_id": row["query_id"], "text": row["query"]}, ensure_ascii=False)
                + "\n"
            )
            mf.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

    (data_dir / "qrels").mkdir(exist_ok=True)
    (data_dir / "fact_qrels").mkdir(exist_ok=True)
    for split in ("train", "dev", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        with (data_dir / "qrels" / f"{split}.tsv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow(("query-id", "corpus-id", "score"))
            for row in split_rows:
                for cid in sorted(_gold_ids([row])):
                    writer.writerow((row["query_id"], cid, 1))
        with (data_dir / "fact_qrels" / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for row in split_rows:
                for idx, fact in enumerate(row["fact_groups"]):
                    fh.write(
                        json.dumps(
                            {"query_id": row["query_id"], "fact_id": idx, **fact},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    dev_rows = [r for r in rows if r["split"] == "dev"]
    test_rows = [r for r in rows if r["split"] == "test"]
    train_rows = [r for r in rows if r["split"] == "train"]
    eval_32_ids = sorted(str(r["query_id"]) for r in dev_rows if r.get("tier") == "dev_std32")
    dev_64_ids = sorted(str(r["query_id"]) for r in dev_rows)
    test_64_ids = sorted(str(r["query_id"]) for r in test_rows)
    meta = {
        "split_schema_version": 2,
        "source": "pat-jj/harness-1-train-data",
        "queries": dict(Counter(str(r["split"]) for r in rows)),
        "eval_32_ids": eval_32_ids,
        "dev_64_ids": dev_64_ids,
        "test_64_ids": test_64_ids,
        "eval_32_ids_sha256": sha256_id_list(eval_32_ids),
        "dev_64_ids_sha256": sha256_id_list(dev_64_ids),
        "test_64_ids_sha256": sha256_id_list(test_64_ids),
        "train_ids_sha256": sha256_id_list([str(r["query_id"]) for r in train_rows]),
    }
    (data_dir / "dataset.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def _download_sec_raw(raw_dir: Path, *, max_workers: int = 8) -> None:
    destinations = [(QUERY_FILE, raw_dir / "queries.parquet")]
    destinations.extend((rel, raw_dir / "corpus" / Path(rel).name) for rel in CORPUS_FILES)
    headers: dict[str, str] = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    pending = [(rel, dst) for rel, dst in destinations if not dst.exists()]

    def fetch_one(item: tuple[str, Path]) -> None:
        rel, dst = item
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".partial")
        for attempt in range(4):
            try:
                with httpx.stream(
                    "GET", f"{HF_ROOT}/{rel}", headers=headers, follow_redirects=True, timeout=300.0
                ) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            fh.write(chunk)
                tmp.replace(dst)
                return
            except Exception:
                tmp.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(fetch_one, pending))


def _document_title(text: str, metadata: Mapping[str, Any]) -> str:
    company = next(
        (
            line.removeprefix("Company:").strip()
            for line in text.splitlines()[:4]
            if line.startswith("Company:")
        ),
        str(metadata.get("ticker") or "SEC filing"),
    )
    form = str(metadata.get("form_type") or "filing")
    filing_date = str(metadata.get("filing_date") or "")
    return " · ".join(v for v in (company, form, filing_date) if v)


def _ensure_output_dir_safe(target_dir: Path, *, overwrite: bool) -> None:
    if not target_dir.exists():
        return
    if not target_dir.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {target_dir}")
    if not overwrite and any(target_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {target_dir}; pass --overwrite to replace it"
        )


def materialize_dataset_dir(
    target_dir: Path,
    populate: Callable[[Path], dict[str, Any]],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build dataset files in a sibling staging directory before swapping into `target_dir`."""
    resolved = target_dir.resolve()
    _ensure_output_dir_safe(resolved, overwrite=overwrite)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{resolved.name}.staging-", dir=resolved.parent))
    backup_dir: Path | None = None
    try:
        meta = populate(stage_dir)
        _ensure_output_dir_safe(resolved, overwrite=overwrite)
        if resolved.exists():
            backup_dir = resolved.parent / f".{resolved.name}.backup-{uuid.uuid4().hex[:8]}"
            resolved.replace(backup_dir)
        try:
            stage_dir.replace(resolved)
        except Exception:
            if backup_dir is not None and backup_dir.exists() and not resolved.exists():
                backup_dir.replace(resolved)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        return meta
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def prepare_sec_dataset(
    raw_dir: Path,
    target_dir: Path,
    *,
    train_size: int = 1024,
    dev_size: int = 64,
    test_size: int = 64,
    seed: int = 42,
    download: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download Harness-1 SEC shards, verify leak-free splits, and build lexical.sqlite3."""
    _ensure_output_dir_safe(target_dir.resolve(), overwrite=overwrite)
    # pyarrow is an optional prep-only dependency omitted from minimal CPU test environments.
    import pyarrow.parquet as pq

    if download:
        _download_sec_raw(raw_dir)
    query_table = pq.read_table(
        raw_dir / "queries.parquet",
        columns=["stage", "dataset_name", "query_id", "query", "answer", "document_ids_json"],
        filters=[("stage", "=", "rl"), ("dataset_name", "=", "sec")],
    )
    raw_rows: list[dict[str, Any]] = []
    for row in query_table.to_pylist():
        qid = str(row["query_id"])
        parts = qid.rsplit("_", 1)
        fid = parts[0] if len(parts) == 2 and parts[1].isdigit() else qid
        raw_rows.append(
            {
                "query_id": qid,
                "family_id": fid,
                "query": str(row["query"]),
                "answer": str(row.get("answer") or ""),
                "fact_groups": json.loads(str(row["document_ids_json"])),
            }
        )

    corpus_paths = [raw_dir / "corpus" / Path(rel).name for rel in CORPUS_FILES]
    available_chunks: set[str] = set()
    for path in corpus_paths:
        available_chunks.update(
            str(v) for v in pq.read_table(path, columns=["chunk_id"]).column("chunk_id").to_pylist()
        )

    selected, pool_stats = select_queries_disjoint(
        raw_rows,
        train_size=train_size,
        dev_size=dev_size,
        test_size=test_size,
        seed=seed,
        available_chunks=available_chunks,
    )
    guards = audit_splits(selected, raw_query_rows=raw_rows)

    def iter_docs() -> Iterator[Document]:
        seen: set[str] = set()
        for path in corpus_paths:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(
                batch_size=8192, columns=["chunk_id", "document_text", "metadata_json"]
            ):
                for row in batch.to_pylist():
                    cid = str(row["chunk_id"])
                    if cid in seen:
                        continue
                    seen.add(cid)
                    text = str(row["document_text"])
                    md = json.loads(str(row.get("metadata_json") or "{}"))
                    yield Document(doc_id=cid, title=_document_title(text, md), text=text)

    def _populate(stage_dir: Path) -> dict[str, Any]:
        meta = write_query_outputs(stage_dir, selected)
        doc_count = build_sqlite_index(stage_dir / "lexical.sqlite3", iter_docs())
        meta["documents"] = doc_count
        meta["pool_stats"] = pool_stats
        meta["split_guards"] = guards
        (stage_dir / "dataset.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return meta

    return materialize_dataset_dir(target_dir, _populate, overwrite=overwrite)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare or audit Harness-1 SEC search splits.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser(
        "prepare", help="Download Harness-1 SEC shards and build SQLite FTS5 index."
    )
    p_prep.add_argument("--raw-dir", type=Path, required=True)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--train-size", type=int, default=1024)
    p_prep.add_argument("--dev-size", type=int, default=64)
    p_prep.add_argument("--test-size", type=int, default=64)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--no-download", action="store_true")
    p_prep.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing non-empty --out-dir after staging the new build.",
    )

    p_audit = sub.add_parser(
        "audit", help="Run split leakage audit on a prepared dataset directory."
    )
    p_audit.add_argument("--data-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        meta = prepare_sec_dataset(
            args.raw_dir,
            args.out_dir,
            train_size=args.train_size,
            dev_size=args.dev_size,
            test_size=args.test_size,
            seed=args.seed,
            download=not args.no_download,
            overwrite=args.overwrite,
        )
        print(json.dumps({"documents": meta["documents"], "queries": meta["queries"]}, indent=2))
    else:
        rows = list(_read_jsonl(args.data_dir / "query_metadata.jsonl"))
        report = audit_splits(rows)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
