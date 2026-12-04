"""Programmatic reasoning benchmark: four verifiable families with difficulty levels.

Every problem is generated from a string seed, so a split is reproducible from its
namespace. Each family returns the prompt, the canonical answer and a deterministic
worked solution (an algorithm trace) used by the off-policy SFT arm.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TypedDict, cast

FAMILIES = ("latin", "trace", "paths", "count")
ANSWER_LINE = "Give your final answer on the last line in the form `Answer: {fmt}`."


LEVELS = {"latin": (4,), "trace": (4, 5, 6), "paths": (6, 7), "count": (3, 4)}
SIZES = {"test": 256, "val": 64, "train": 384}
Cell = tuple[int, int]
Inequality = tuple[Cell, Cell]


class ProblemBody(TypedDict):
    prompt: str
    answer: str
    worked: str
    meta: dict[str, object]


@dataclass(frozen=True)
class Problem:
    id: str
    family: str
    level: int
    prompt: str
    answer: str
    worked: str
    meta: dict[str, object]


def _latin_solutions(
    n: int, givens: dict[Cell, int], ineqs: list[Inequality], limit: int = 2
) -> list[list[list[int]]]:
    grid = [[0] * n for _ in range(n)]
    for (r, c), v in givens.items():
        grid[r][c] = v
    cells = [(r, c) for r in range(n) for c in range(n) if (r, c) not in givens]
    by_cell: dict[Cell, list[Inequality]] = {}
    for a, b in ineqs:
        by_cell.setdefault(a, []).append((a, b))
        by_cell.setdefault(b, []).append((a, b))
    out = []

    def ok(r: int, c: int, v: int) -> bool:
        if any(grid[r][j] == v for j in range(n)) or any(
            grid[i][c] == v for i in range(n)
        ):
            return False
        grid[r][c] = v
        good = all(
            grid[a[0]][a[1]] == 0
            or grid[b[0]][b[1]] == 0
            or grid[a[0]][a[1]] < grid[b[0]][b[1]]
            for a, b in by_cell.get((r, c), [])
        )
        grid[r][c] = 0
        return good

    def rec(k: int) -> None:
        if len(out) >= limit:
            return
        if k == len(cells):
            out.append([row[:] for row in grid])
            return
        r, c = cells[k]
        for v in range(1, n + 1):
            if ok(r, c, v):
                grid[r][c] = v
                rec(k + 1)
                grid[r][c] = 0

    rec(0)
    return out


def _cell(rc: Cell) -> str:
    return f"r{rc[0] + 1}c{rc[1] + 1}"


def _latin_propagate(
    n: int, givens: dict[Cell, int], ineqs: list[Inequality]
) -> tuple[bool, list[str]]:
    """Solve with singles and inequality bounds only; return (solved, trace lines)."""
    cand = {
        (r, c): ({givens[(r, c)]} if (r, c) in givens else set(range(1, n + 1)))
        for r in range(n)
        for c in range(n)
    }
    fixed = {rc: next(iter(v)) for rc, v in cand.items() if len(v) == 1}
    trace: list[str] = []

    def eliminate() -> bool:
        changed = False
        for (r, c), v in fixed.items():
            for j in range(n):
                for rc in ((r, j), (j, c)):
                    if rc != (r, c) and v in cand[rc]:
                        cand[rc].discard(v)
                        changed = True
        for a, b in ineqs:
            hi, lo = max(cand[b]), min(cand[a])
            na = {x for x in cand[a] if x < hi}
            nb = {x for x in cand[b] if x > lo}
            if na != cand[a] or nb != cand[b]:
                cand[a], cand[b] = na, nb
                changed = True
        return changed

    while len(fixed) < n * n:
        while eliminate():
            pass
        if any(not v for v in cand.values()):
            return False, trace
        progress = False
        for rc in sorted(cand):
            if rc not in fixed and len(cand[rc]) == 1:
                fixed[rc] = next(iter(cand[rc]))
                r, c = rc
                row = sorted(
                    v for (i, j), v in fixed.items() if i == r and (i, j) != rc
                )
                col = sorted(
                    v for (i, j), v in fixed.items() if j == c and (i, j) != rc
                )
                bounds = [f"{_cell(a)}<{_cell(b)}" for a, b in ineqs if rc in (a, b)]
                why = f"row has {row or '-'}, column has {col or '-'}"
                if bounds:
                    why += f", bounds {', '.join(bounds)}"
                trace.append(f"{_cell(rc)} = {fixed[rc]} ({why})")
                progress = True
                break
        if progress:
            continue
        for unit_kind, idx, v in itertools.product(
            ("row", "column"), range(n), range(1, n + 1)
        ):
            unit = (
                [(idx, j) for j in range(n)]
                if unit_kind == "row"
                else [(j, idx) for j in range(n)]
            )
            spots = [rc for rc in unit if v in cand[rc]]
            if len(spots) == 1 and spots[0] not in fixed:
                rc = spots[0]
                cand[rc] = {v}
                fixed[rc] = v
                trace.append(
                    f"{_cell(rc)} = {v} (only place for {v} in {unit_kind} {idx + 1})"
                )
                progress = True
                break
        if not progress:
            return False, trace
    return True, trace


def _random_latin(rng: random.Random, n: int) -> list[list[int]]:
    grid = [[0] * n for _ in range(n)]

    def fill(k: int) -> bool:
        if k == n * n:
            return True
        r, c = divmod(k, n)
        values = list(range(1, n + 1))
        rng.shuffle(values)
        for v in values:
            if all(grid[r][j] != v for j in range(c)) and all(
                grid[i][c] != v for i in range(r)
            ):
                grid[r][c] = v
                if fill(k + 1):
                    return True
        grid[r][c] = 0
        return False

    fill(0)
    return grid


def gen_latin(rng: random.Random, level: int) -> ProblemBody:
    n = {1: 4, 2: 5, 3: 5, 4: 6, 5: 6, 6: 7, 7: 7, 8: 8}[level]
    n_ineq = {1: 3, 2: 4, 3: 6, 4: 6, 5: 8, 6: 9, 7: 11, 8: 12}[level]
    keep_extra = {1: 4, 2: 3, 3: 1, 4: 2, 5: 0, 6: 0, 7: 0, 8: 0}[level]
    while True:
        sol = _random_latin(rng, n)
        adj = [((r, c), (r, c + 1)) for r in range(n) for c in range(n - 1)]
        adj += [((r, c), (r + 1, c)) for r in range(n - 1) for c in range(n)]
        rng.shuffle(adj)
        ineqs = []
        for a, b in adj[:n_ineq]:
            ineqs.append((a, b) if sol[a[0]][a[1]] < sol[b[0]][b[1]] else (b, a))
        givens = {(r, c): sol[r][c] for r in range(n) for c in range(n)}
        order = list(givens)
        rng.shuffle(order)
        for rc in order:
            trial = dict(givens)
            del trial[rc]
            if _latin_propagate(n, trial, ineqs)[0]:
                givens = trial
        # Re-add a few givens at easier levels.
        missing = [rc for rc in order if rc not in givens]
        for rc in missing[:keep_extra]:
            givens[rc] = sol[rc[0]][rc[1]]
        if len(_latin_solutions(n, givens, ineqs)) != 1:
            continue
        solved, trace = _latin_propagate(n, givens, ineqs)
        if solved:
            break
    rows = []
    for r in range(n):
        rows.append(
            " ".join(str(givens[(r, c)]) if (r, c) in givens else "." for c in range(n))
        )
    ineq_text = ", ".join(f"{_cell(a)} < {_cell(b)}" for a, b in sorted(ineqs))
    answer = "/".join("".join(str(v) for v in row) for row in sol)
    prompt = (
        f"Fill this {n}x{n} grid so that every row and every column contains each of the "
        f"digits 1 to {n} exactly once. Cells are named rRcC (row R, column C, both counted "
        f"from 1). Dots are empty cells.\n\n" + "\n".join(rows) + "\n\n"
        f"The filled grid must also satisfy these inequalities: {ineq_text}.\n\n"
        "The solution is unique. "
        + ANSWER_LINE.format(fmt="row1/row2/...")
        + f" Write each row as its {n} digits with no spaces, for example "
        f"`Answer: {'/'.join(['1' * n] * 2)}/...`."
    )
    worked = (
        "Use row/column elimination, the inequality bounds and singles.\n"
        + "\n".join(trace)
        + "\nFilled grid:\n"
        + "\n".join("".join(str(v) for v in row) for row in sol)
    )
    return {
        "prompt": prompt,
        "answer": answer,
        "worked": worked,
        "meta": {
            "n": n,
            "givens": len(givens),
            "inequalities": len(ineqs),
            "deductions": len(trace),
        },
    }


# ---------------------------------------------------------------- program tracing

_VARS = ("a", "b", "c", "d")


def _expr(rng: random.Random, names: tuple[str, ...], small: bool = False) -> str:
    x, y = rng.sample(names, 2)
    k = rng.randint(2, 9)
    m = rng.choice((7, 9, 11, 13, 17, 19, 23))
    forms = [
        f"({x} * {k} + {y}) % {m}",
        f"{x} + {y} * {k % 4 + 1}",
        f"abs({x} - {y}) + {k}",
        f"({x} + {k}) * ({y} % 3 + 1) % {m * 3}",
        f"{x} // 2 + {y}",
        f"max({x}, {y}) - min({x}, {y}) % {k}",
    ]
    return rng.choice(forms[:3] if small else forms)


def _block(
    rng: random.Random,
    depth: int,
    budget: list[int],
    level: int,
    indent: str,
    loop_var: str | None,
) -> list[str]:
    lines: list[str] = []
    names = _VARS + ((loop_var,) if loop_var else ())
    n_stmts = rng.randint(2, 3) if depth else rng.randint(3, 4)
    for _ in range(n_stmts):
        if budget[0] <= 0:
            break
        budget[0] -= 1
        kind = rng.random()
        tgt = rng.choice(_VARS)
        if kind < 0.35:
            lines.append(f"{indent}{tgt} = {_expr(rng, names)}")
        elif kind < 0.5:
            idx = f"{rng.choice(names)} % len(xs)"
            lines.append(f"{indent}xs[{idx}] = (xs[{idx}] + {rng.choice(names)}) % 10")
        elif kind < 0.62:
            op = rng.choice(
                [
                    "xs.append({e} % 10)",
                    "xs.insert(0, {e} % 10)",
                    "{t} += xs.pop(0)",
                    "xs.sort()",
                    "xs.reverse()",
                    "{t} += sum(xs) % 7",
                ]
            )
            if "pop" in op:
                lines.append(f"{indent}if len(xs) > 2:")
                lines.append(f"{indent}    {op.format(t=tgt, e=rng.choice(names))}")
            else:
                lines.append(f"{indent}{op.format(t=tgt, e=rng.choice(names))}")
        elif kind < 0.82 or depth >= (2 if level >= 4 else 1):
            x = rng.choice(names)
            k = rng.choice((2, 3, 4, 5))
            r = rng.randrange(k)
            lines.append(f"{indent}if {x} % {k} == {r}:")
            lines.append(f"{indent}    {tgt} = {_expr(rng, names, small=True)}")
            lines.append(f"{indent}else:")
            other = rng.choice([v for v in _VARS if v != tgt])
            lines.append(f"{indent}    {other} = {_expr(rng, names, small=True)}")
        else:
            lv = "ijk"[depth]
            iters = rng.randint(2, 3 + level // 2)
            if rng.random() < 0.7 or depth:
                lines.append(f"{indent}for {lv} in range({iters}):")
            else:
                lines.append(
                    f"{indent}for {lv} in range({rng.randint(1, 2)}, len(xs)):"
                )
            lines.extend(_block(rng, depth + 1, budget, level, indent + "    ", lv))
    return lines or [f"{indent}{rng.choice(_VARS)} += 1"]


def _run_program(src: str) -> tuple[object, list[str]]:
    trace: list[str] = []

    def snap(label: str, env: dict[str, object]) -> None:
        state = ", ".join(f"{v}={env[v]}" for v in _VARS)
        trace.append(f"{label}: {state}, xs={env['xs']}")

    env: dict[str, object] = {
        "__builtins__": {
            "abs": abs,
            "max": max,
            "min": min,
            "len": len,
            "sum": sum,
            "range": range,
            "str": str,
            "dict": dict,
            "list": list,
        }
    }
    env["_snap"] = snap
    exec(compile(src, "<gen>", "exec"), env)  # noqa: S102 -- source is generated locally
    return env["_result"], trace


def gen_trace(rng: random.Random, level: int) -> ProblemBody:
    budget_n = {1: 6, 2: 9, 3: 12, 4: 15, 5: 19, 6: 24, 7: 30, 8: 36}[level]
    while True:
        init = [f"{v} = {rng.randint(0, 12)}" for v in _VARS]
        init.append(f"xs = {[rng.randint(0, 9) for _ in range(rng.randint(4, 6))]}")
        body: list[str] = []
        budget = [budget_n]
        while budget[0] > 0:
            body.extend(_block(rng, 0, budget, level, "", None))
        final = f"print(a * 3 + b - c + d * 2 + sum(xs) * {rng.randint(2, 5)})"
        program = "\n".join(init + body + [final])
        # Instrumented copy: snapshot after each top-level statement and outer loop iteration.
        inst: list[str] = []
        for line in init:
            inst.append(line)
        lines = body
        i = 0
        while i < len(lines):
            line = lines[i]
            j = i + 1
            while j < len(lines) and lines[j].startswith(" "):
                j += 1
            chunk = lines[i:j]
            head = line.rstrip(":").replace("'", "")
            if line.startswith("for "):
                inst.extend(chunk)
                lv = line.split()[1]
                inst.append(
                    f"    _snap('after `{head}` pass {lv}=' + str({lv}), dict(a=a, b=b, c=c, d=d, xs=list(xs)))"
                )
            else:
                inst.extend(chunk)
                inst.append(
                    f"_snap('after `{head}`', dict(a=a, b=b, c=c, d=d, xs=list(xs)))"
                )
            i = j
        inst.append(final.replace("print(", "_result = ("))
        try:
            result, trace = _run_program("\n".join(inst))
        except (ArithmeticError, IndexError, SyntaxError):
            continue
        if (
            not isinstance(result, int)
            or abs(result) > 10**6
            or len(trace) > 40 + 12 * level
        ):
            continue
        break
    prompt = (
        "What does this Python program print? Trace it carefully by hand.\n\n```python\n"
        + program
        + "\n```\n\n"
        + ANSWER_LINE.format(fmt="<integer>")
    )
    worked = "Track every variable after each statement (and after each pass of a top-level loop).\n"
    worked += "\n".join(trace) + f"\nFinal print value: {result}"
    return {
        "prompt": prompt,
        "answer": str(result),
        "worked": worked,
        "meta": {"lines": len(program.splitlines()), "snapshots": len(trace)},
    }


# ---------------------------------------------------------------- hop-limited shortest paths


def gen_paths(rng: random.Random, level: int) -> ProblemBody:
    n = {1: 7, 2: 9, 3: 11, 4: 12, 5: 14, 6: 16, 7: 18, 8: 20}[level]
    deg = {1: 2.0, 2: 2.3, 3: 2.6, 4: 2.8, 5: 3.0, 6: 3.2, 7: 3.3, 8: 3.5}[level]
    hops = {1: 3, 2: 3, 3: 4, 4: 4, 5: 5, 6: 5, 7: 6, 8: 6}[level]
    names = [f"N{i}" for i in range(n)]
    inf = math.inf
    while True:
        edges: dict[tuple[int, int], int] = {}
        target_edges = int(n * deg)
        while len(edges) < target_edges:
            u, v = rng.sample(range(n), 2)
            if (u, v) not in edges:
                edges[(u, v)] = rng.randint(1, 20)
        s, t = rng.sample(range(n), 2)
        # Bellman-Ford with a hop limit; row h = best cost using at most h edges.
        table = [[inf] * n for _ in range(hops + 1)]
        table[0][s] = 0
        for h in range(1, hops + 1):
            table[h] = table[h - 1][:]
            for (u, v), w in edges.items():
                if table[h - 1][u] + w < table[h][v]:
                    table[h][v] = table[h - 1][u] + w
        best = table[hops][t]
        # Unlimited-hop optimum, to require the hop limit to bind sometimes.
        dist = table[hops][:]
        for _ in range(n):
            for (u, v), w in edges.items():
                dist[v] = min(dist[v], dist[u] + w)
        unlimited = dist[t]
        if best == inf or table[1][t] != inf:
            continue
        # Mostly keep instances where the hop limit changes the answer.
        if not (unlimited < best or (table[hops - 1][t] > best and rng.random() < 0.3)):
            continue
        break
    edge_text = "\n".join(
        f"{names[u]} -> {names[v]} (cost {w})" for (u, v), w in sorted(edges.items())
    )
    prompt = (
        f"A directed graph has nodes N0 to N{n - 1} and these one-way edges:\n\n{edge_text}\n\n"
        f"What is the minimum total cost of a path from {names[s]} to {names[t]} that uses at most "
        f"{hops} edges? Edges can only be traversed in the given direction.\n\n"
        + ANSWER_LINE.format(fmt="<integer>")
    )
    lines = [
        f"Let best_h(X) be the cheapest cost from {names[s]} to X using at most h edges."
    ]
    for h in range(1, hops + 1):
        reach = ", ".join(
            f"{names[v]}={table[h][v]}" for v in range(n) if table[h][v] < inf
        )
        lines.append(f"h={h}: {reach}")
    lines.append(f"Cheapest with at most {hops} edges to {names[t]}: {best}")
    return {
        "prompt": prompt,
        "answer": str(best),
        "worked": "\n".join(lines),
        "meta": {
            "n": n,
            "edges": len(edges),
            "hops": hops,
            "unlimited_best": unlimited,
            "binding": unlimited < best,
        },
    }


# ---------------------------------------------------------------- modular counting


def gen_count(rng: random.Random, level: int) -> ProblemBody:
    if rng.random() < 0.5:
        return _count_sequences(rng, level)
    return _count_divisible(rng, level)


def _count_sequences(rng: random.Random, level: int) -> ProblemBody:
    n = {1: 4, 2: 5, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9, 8: 10}[level] + rng.randint(0, 1)
    k = {1: 3, 2: 3, 3: 4, 4: 4, 5: 4, 6: 5, 7: 5, 8: 5}[level]
    m = rng.choice(
        {
            1: (3, 4),
            2: (3, 4, 5),
            3: (4, 5),
            4: (4, 5, 6),
            5: (5, 6),
            6: (6, 7),
            7: (7, 8),
            8: (8, 9),
        }[level]
    )
    r = rng.randrange(m)
    banned = rng.randint(1, k)
    q = rng.randint(4, 2 * k - 1)
    # f[(x, s)] = valid prefixes ending in x with sum = s (mod m).
    dp = {(x, x % m): 1 for x in range(1, k + 1) if x != banned}
    lines = [
        f"Let f_i(x, s) count valid prefixes of length i ending in x with sum = s (mod {m}). "
        f"A step x -> y is allowed when y != x and x + y != {q}."
    ]

    def show(i: int, table: dict[tuple[int, int], int]) -> str:
        parts = []
        for x in range(1, k + 1):
            row = [table.get((x, s), 0) for s in range(m)]
            parts.append(f"x={x}: {row}")
        return f"i={i}: " + "; ".join(parts)

    lines.append(show(1, dp))
    for i in range(2, n + 1):
        nxt: dict[tuple[int, int], int] = {}
        for (x, s), cnt in dp.items():
            for y in range(1, k + 1):
                if y != x and x + y != q:
                    key = (y, (s + y) % m)
                    nxt[key] = nxt.get(key, 0) + cnt
        dp = nxt
        lines.append(show(i, dp))
    total = sum(cnt for (x, s), cnt in dp.items() if s == r)
    lines.append(f"Sum of f_{n}(x, {r}) over x = {total}")
    prompt = (
        f"How many sequences (x_1, x_2, ..., x_{n}) satisfy all of the following?\n"
        f"- Each x_i is an integer from 1 to {k}.\n"
        f"- Consecutive terms differ: x_i != x_(i+1) for every i.\n"
        f"- No two consecutive terms add up to {q}: x_i + x_(i+1) != {q} for every i.\n"
        f"- x_1 != {banned}.\n"
        f"- The sum x_1 + ... + x_{n} leaves remainder {r} when divided by {m}.\n\n"
        + ANSWER_LINE.format(fmt="<integer>")
    )
    return {
        "prompt": prompt,
        "answer": str(total),
        "worked": "\n".join(lines),
        "meta": {
            "subtype": "sequences",
            "n": n,
            "k": k,
            "m": m,
            "q": q,
            "banned": banned,
            "residue": r,
        },
    }


def _count_divisible(rng: random.Random, level: int) -> ProblemBody:
    size = {1: 3, 2: 3, 3: 4, 4: 4, 5: 5, 6: 5, 7: 5, 8: 6}[level]
    exactly = {1: 1, 2: 2, 3: 1, 4: 2, 5: 2, 6: 3, 7: 2, 8: 3}[level]
    top = rng.randint(
        *{
            1: (300, 999),
            2: (1000, 4999),
            3: (2000, 9999),
            4: (5000, 19999),
            5: (10000, 49999),
            6: (20000, 99999),
            7: (50000, 199999),
            8: (100000, 999999),
        }[level]
    )
    pool = [4, 6, 9, 10, 12, 14, 15, 21, 22, 25, 26, 33, 35]
    while True:
        mods = sorted(rng.sample(pool, size))
        if all(math.gcd(a, b) < min(a, b) for a, b in itertools.combinations(mods, 2)):
            break
    counts = [0] * (size + 1)
    # Exact count via inclusion-exclusion over subsets, trace the subset terms.
    lines = [
        f"Let A_m be the multiples of m in [1, {top}]; |A_S| = floor({top} / lcm(S))."
    ]
    sizes: dict[int, int] = {}
    for j in range(1, size + 1):
        terms = []
        total = 0
        for sub in itertools.combinations(mods, j):
            lcm = math.lcm(*sub)
            terms.append(f"lcm({','.join(map(str, sub))})={lcm}->{top // lcm}")
            total += top // lcm
        sizes[j] = total
        lines.append(f"S_{j} = " + ", ".join(terms) + f"; S_{j} = {total}")
    # Number in exactly e sets: sum_{j>=e} (-1)^{j-e} C(j, e) S_j.
    answer = sum(
        (-1) ** (j - exactly) * math.comb(j, exactly) * sizes[j]
        for j in range(exactly, size + 1)
    )
    lines.append(
        f"Exactly {exactly}: sum over j>={exactly} of (-1)^(j-{exactly}) C(j,{exactly}) S_j = {answer}"
    )
    if top <= 20000:
        brute = sum(
            1 for x in range(1, top + 1) if sum(x % q == 0 for q in mods) == exactly
        )
        assert brute == answer, (brute, answer)
    del counts
    word = {1: "exactly one", 2: "exactly two", 3: "exactly three"}[exactly]
    prompt = (
        f"How many integers x with 1 <= x <= {top} are divisible by {word} of the numbers "
        f"{', '.join(map(str, mods))}?\n\n" + ANSWER_LINE.format(fmt="<integer>")
    )
    return {
        "prompt": prompt,
        "answer": str(answer),
        "worked": "\n".join(lines),
        "meta": {
            "subtype": "divisible",
            "moduli": mods,
            "top": top,
            "exactly": exactly,
        },
    }


GENERATORS: dict[str, Callable[[random.Random, int], ProblemBody]] = {
    "latin": gen_latin,
    "trace": gen_trace,
    "paths": gen_paths,
    "count": gen_count,
}


def make_problem(namespace: str, family: str, level: int, index: int) -> Problem:
    key = f"{namespace}:{family}:{level}:{index}"
    rng = random.Random(hashlib.sha256(key.encode()).hexdigest())
    body = GENERATORS[family](rng, level)
    return Problem(id=key, family=family, level=level, **body)


def prompt_digest(prompt: str) -> str:
    return hashlib.sha256(" ".join(prompt.split()).encode()).hexdigest()


def counting_key(problem: Problem) -> tuple[object, ...] | None:
    """Represent modular-counting instances modulo reflection of the alphabet."""
    if problem.family != "count":
        return None
    meta = problem.meta
    if meta["subtype"] == "divisible":
        return (
            "divisible",
            tuple(cast(list[int], meta["moduli"])),
            meta["top"],
            meta["exactly"],
        )
    n, k, m, q, banned, residue = (
        cast(int, meta[key]) for key in ("n", "k", "m", "q", "banned", "residue")
    )
    # Reflect x to k + 1 - x, including the sum residue and forbidden pair sum.
    return (
        "sequences",
        n,
        k,
        m,
        min(
            (q, banned, residue),
            (2 * (k + 1) - q, k + 1 - banned, (n * (k + 1) - residue) % m),
        ),
    )


@cache
def build_splits() -> dict[str, tuple[Problem, ...]]:
    """Keep test and validation fixed, and replace equivalent training items."""
    seen: set[str] = set()
    held_out_counts: set[tuple[object, ...]] = set()
    splits: dict[str, tuple[Problem, ...]] = {}
    for split, size in SIZES.items():
        rows = []
        for family, levels in LEVELS.items():
            index = 0
            family_rows = []
            for position in range(size // len(LEVELS)):
                level = levels[position % len(levels)]
                while True:
                    problem = make_problem(split, family, level, index)
                    index += 1
                    digest = prompt_digest(problem.prompt)
                    if digest not in seen:
                        seen.add(digest)
                        family_rows.append(problem)
                        break
            for problem in family_rows:
                key = counting_key(problem)
                if split == "train" and key in held_out_counts:
                    while True:
                        problem = make_problem(split, family, problem.level, index)
                        index += 1
                        digest = prompt_digest(problem.prompt)
                        if (
                            digest not in seen
                            and counting_key(problem) not in held_out_counts
                        ):
                            seen.add(digest)
                            break
                if split != "train" and key is not None:
                    held_out_counts.add(key)
                rows.append(problem)
        splits[split] = tuple(rows)
    return splits


ANSWER_RE = re.compile(
    r"^[* ]*answer[* ]*[:：][* ]*(.+)$", re.IGNORECASE | re.MULTILINE
)
BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
INTEGER_RE = re.compile(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)")
STOP_MARKERS = ("<|endoftext|>", "<|user|>", "<|observation|>")


def grade(problem: Problem, completion: str, *, require_thinking: bool = True) -> bool:
    """Grade the last answer after the thinking boundary, when one is expected."""
    completion = completion.strip()
    if require_thinking or "<think>" in completion:
        _, boundary, completion = completion.partition("</think>")
        if not boundary:
            return False
    for marker in STOP_MARKERS:
        completion = completion.removesuffix(marker)
    answers = ANSWER_RE.findall(completion)
    if not answers:
        return False
    answer = answers[-1].strip().strip("`*$ ").rstrip(".").strip("`*$ ")
    if boxed := BOXED_RE.fullmatch(answer):
        answer = boxed[1]
    if problem.family == "latin":
        answer = re.sub(r"\s+", "", answer).replace("|", "/")
        return answer == problem.answer
    return bool(
        INTEGER_RE.fullmatch(answer)
        and int(answer.replace(",", "")) == int(problem.answer)
    )
