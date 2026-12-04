"""Synthetic PyTorch fusion-DAG generator and zero-leakage KernelBench split loader.

Generates 18 typed synthetic operator families (974 AST-deduplicated training candidates),
8 disjoint frontier custom families (24 test tasks), and loads pinned KernelBench L1/L2/L3
splits with strict zero-leakage assertions across train, dev, and test_64.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import linecache
import random
import sys
import threading
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from pathlib import Path
from textwrap import indent
from types import ModuleType
from typing import Any

COMPILE_MODE = "max-autotune-no-cudagraphs"
KERNELBENCH_REVISION = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
SPLITS = ("train", "train_candidates", "dev", "test_64")
LEAKAGE_KEYS = ("pid", "family", "code_sha256", "graph_sha256", "ref_hash")

DEV_KB_IDS: dict[int, set[int]] = {
    1: {4, 14, 21, 22, 27, 29, 30, 31, 32, 36, 95, 100},
    2: {2, 5, 8, 10, 16, 21, 25, 30, 36, 49, 54, 66},
}
TEST_KB_IDS: dict[int, set[int]] = {
    1: {5, 19, 23, 25, 26, 33, 34, 37, 41, 44, 47, 49, 89, 94, 96, 97},
    2: {9, 58, 75, 78, 88, 90, 93, 96},
    3: {2, 5, 7, 9, 11, 15, 17, 20, 24, 26, 27, 32, 34, 44, 45, 48},
}
L1_GROUPS: list[set[int]] = [
    {19, 20},
    {21, 28},
    {23, 24},
    {26, 88},
    {33},
    {34},
    {35, 36, 40},
    {37, 38, 39},
    {41, 42, 43},
    {44, 45, 46},
    {47, 48},
    {49, 51, 52, 53},
    {89, 90, 91, 92, 93},
    {94},
    {95, 98},
    {96},
    {99},
    {100},
]
L3_GROUPS: list[set[int]] = [
    {1, 2, 3},
    {4},
    {5},
    {6, 7},
    {8, 9, 10},
    {11, 12},
    {13, 14, 15, 16},
    {17, 18},
    {19, 20},
    {21, 22, 23, 24},
    {25, 26},
    {27},
    {28, 31, 32},
    {29, 30},
    {33, 34},
    {35, 36, 37, 38},
    {39, 40, 41, 42},
    {43, 44, 50},
    {45},
    {46, 47},
    {48, 49},
]
L3_BATCH: dict[int, int] = {
    2: 8,
    5: 8,
    7: 4,
    9: 2,
    11: 2,
    15: 2,
    17: 4,
    20: 4,
    24: 4,
    26: 4,
    27: 4,
    32: 4,
    34: 8,
    44: 4,
    45: 2,
    48: 4,
}

# 13 test_64 IDs with documented earlier public-benchmark exposure; dropping them gives unseen_51.
HISTORICAL_EXPOSED_TEST_PIDS: frozenset[str] = frozenset(
    {
        "L2/58_ConvTranspose3d_LogSumExp_HardSwish_Subtract_Clamp",
        "L2/75_Gemm_GroupNorm_Min_BiasAdd",
        "L3/2_ShallowWideMLP",
        "L3/5_AlexNet",
        "L3/7_GoogleNetInceptionV1",
        "L3/11_VGG16",
        "L3/20_MobileNetV2",
        "L3/24_EfficientNetB2",
        "L3/26_ShuffleNet",
        "L3/27_RegNet",
        "L3/32_ConvolutionalVisionTransformer",
        "L3/34_VanillaRNNHidden",
        "L3/45_UNetSoftmax",
    }
)

_BASE_MODULE = """import math
import torch
import torch.nn.functional as F

class Model(torch.nn.Module):
    def forward(self, *args):
        return reference(*args)

def get_init_inputs():
    return []
"""

_REFERENCE_LOCK = threading.RLock()


def sha256_hex(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class _StripLiterals(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        return ast.Constant(type(node.value).__name__)


def make_record(
    *,
    code: str,
    shapes: Sequence[Any],
    **meta: object,
) -> dict[str, Any]:
    """Attach source, literal-stripped AST graph, and reference-plus-shape digests to a task."""
    tree = ast.parse(code)
    ref = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reference"),
        None,
    )
    graph = sha256_hex(ast.dump(_StripLiterals().visit(ref or tree), include_attributes=False))
    identity: list[Any] = [code, list(shapes), meta.get("adapter", "native")]
    if meta.get("parameter_transforms"):
        identity.append(meta["parameter_transforms"])
    return {
        **meta,
        "code": code,
        "code_sha256": sha256_hex(code),
        "graph_sha256": graph,
        "ref_hash": sha256_hex(canonical_json(identity)),
        "shapes": [
            {"shape_key": sha256_hex(canonical_json(spec)), "spec": spec} for spec in shapes
        ],
    }


def _tensor(
    shape: tuple[int, ...],
    dtype: str = "float32",
    kind: str = "normal",
    **kwargs: object,
) -> dict[str, Any]:
    return {"shape": list(shape), "dtype": dtype, "kind": kind, **kwargs}


def _source(args: str, lines: Iterable[str]) -> str:
    return _BASE_MODULE + f"\ndef reference({args}):\n" + indent("\n".join(lines), "    ") + "\n"


def _synth_task(
    split: str,
    family: str,
    name: str,
    args: str,
    lines: Sequence[str],
    shapes: Sequence[list[dict[str, Any]]],
    oracle_atol: float = 3e-4,
    **fields: object,
) -> dict[str, Any]:
    return make_record(
        pid=f"{split}/{family}/{name}",
        split=split,
        family=family,
        name=name,
        code=_source(args, lines),
        shapes=shapes,
        tier="strict",
        origin="synthetic" if split == "train" else "custom",
        oracle_atol=oracle_atol,
        **fields,
    )


def _norm_tasks() -> Iterable[dict[str, Any]]:
    norms = {
        "rms": ["y = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)"],
        "layer": [
            "c = z - z.mean(-1, keepdim=True)",
            "y = c * torch.rsqrt(c.square().mean(-1, keepdim=True) + 1e-5)",
        ],
        "group": [
            "g = z.reshape(z.shape[0], 4, -1)",
            "c = g - g.mean(-1, keepdim=True)",
            "y = (c * torch.rsqrt(c.square().mean(-1, keepdim=True) + 1e-5)).reshape_as(z)",
        ],
    }
    inputs = {
        "preadd": "z = x + r",
        "highway": "z = torch.lerp(x, r, w.sigmoid())",
        "biasadd": "z = (x + b) + r",
    }
    gates = {
        "swi": "F.silu(b)",
        "geglu": "F.gelu(b, approximate='tanh')",
        "sigmoid": "b.sigmoid()",
        "tanh": "b.tanh()",
    }
    tails = {
        "direct": "return o",
        "postadd": "return o + r",
        "dropout": "return torch.where(m, o * 1.25, 0)",
        "cast": "return o.to(torch.bfloat16)",
        "dual": "return o, z",
        "maskedres": "return torch.where(m, o, r)",
    }
    for norm, pre, gate, tail in product(norms, inputs, gates, tails):
        lines = [inputs[pre], *norms[norm], f"o = (y * w + b) * {gates[gate]}", tails[tail]]
        shapes = [
            [
                _tensor((n, d)),
                _tensor((n, d)),
                _tensor((d,)),
                _tensor((d,)),
                _tensor((n, d), "bool", "dropout"),
            ]
            for n, d in ((4096, 2048), (2880, 2560))
        ]
        yield _synth_task(
            "train",
            "residual_gated_normalization",
            "_".join((norm, pre, gate, tail)),
            "x, r, w, b, m",
            lines,
            shapes,
            oracle_atol=0.035 if tail == "cast" else 3e-4,
        )


def _reduction_tasks() -> Iterable[dict[str, Any]]:
    pre = {
        "bias": "x + b",
        "scaled_bias": "x * 0.75 + b",
        "clipped": "(x + b).clamp(-2.5, 2.5)",
        "soft_cap": "3 * (x / 3).tanh() + b",
    }
    ops = {
        "lse": ["o = torch.logsumexp(z, dim=-1)"],
        "softmax_moment": ["o = (z.softmax(-1) * b).sum(-1)"],
        "smoothed_ce": [
            "logp = z.log_softmax(-1)",
            "p = logp.gather(-1, t[:, None]).squeeze(-1)",
            "o = -0.9 * p - 0.1 * logp.mean(-1)",
        ],
        "focal": [
            "p = z.log_softmax(-1).gather(-1, t[:, None]).squeeze(-1)",
            "o = -p * (-p.expm1()).square()",
        ],
        "kl": ["p = b.log_softmax(-1)", "o = (p.exp() * (p - z.log_softmax(-1))).sum(-1)"],
        "topk_margin": [
            "v = z.topk(8, dim=-1).values",
            "o = (v[:, :1] - v[:, 1:]).mean(-1)",
        ],
    }
    masks = {
        "raw": [],
        "masked": ["z = torch.where(m | F.one_hot(t, z.shape[-1]).bool(), z, -12.0)"],
    }
    tails = {
        "rows": "return o",
        "weighted": "return o * w.sigmoid()",
        "centered": "return o - w",
        "log_weighted": "return (o * w.sigmoid()).asinh()",
    }
    for p, op, mask, tail in product(pre, ops, masks, tails):
        lines = [f"z = {pre[p]}", *masks[mask], *ops[op], tails[tail]]
        shapes = [
            [
                _tensor((n, d)),
                _tensor((d,)),
                _tensor((n,), "int64", "indices", high=d),
                _tensor((n, d), "bool", "mask"),
                _tensor((n,)),
            ]
            for n, d in ((4096, 2048), (3072, 2560))
        ]
        yield _synth_task(
            "train",
            "row_probability_reduction",
            "_".join((p, op, mask, tail)),
            "x, b, t, m, w",
            lines,
            shapes,
        )


def _sequence_tasks() -> Iterable[dict[str, Any]]:
    transforms = {
        "scaled": ["q = q * 0.125", "k = k * 0.5"],
        "positive": ["q = F.elu(q) + 1", "k = F.elu(k) + 1"],
        "normalized": ["q = F.normalize(q, dim=-1)", "k = F.normalize(k, dim=-1)"],
        "bounded": ["q = q.tanh()", "k = k.tanh()"],
        "key_rotated": [
            "lo, hi = k.chunk(2, dim=-1)",
            "k = torch.cat((0.8 * lo - 0.6 * hi, 0.6 * lo + 0.8 * hi), -1)",
        ],
        "rotary_qk": [
            "c, s = b[..., ::2].cos(), b[..., ::2].sin()",
            "ql, qh = q.chunk(2, dim=-1)",
            "kl, kh = k.chunk(2, dim=-1)",
            "q = torch.cat((c * ql - s * qh, s * ql + c * qh), -1)",
            "k = torch.cat((c * kl - s * kh, s * kl + c * kh), -1)",
        ],
    }
    dots = ["p = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])"]
    dist = ["i = torch.arange(q.shape[-2], device=q.device)", "d = i[:, None] - i[None, :]"]
    mechanisms: dict[str, tuple[str, list[str]]] = {
        "dense": ("q, k, v, b", [*dots, "o = p.softmax(-1) @ v"]),
        "causal": (
            "q, k, v, b",
            [*dots, *dist, "o = p.masked_fill(d < 0, -torch.inf).softmax(-1) @ v"],
        ),
        "window": (
            "q, k, v, b",
            [
                *dots,
                *dist,
                "o = p.masked_fill((d < 0) | (d >= 32), -torch.inf).softmax(-1) @ v",
            ],
        ),
        "gqa": (
            "q, k, v, b",
            [
                "q = q.unflatten(0, (k.shape[0], 2))",
                "k = k[:, None]",
                "v = v[:, None]",
                *dots,
                *dist,
                "o = p.masked_fill(d < 0, -torch.inf).softmax(-1) @ v",
                "o = o.flatten(0, 1)",
            ],
        ),
        "linear": (
            "q, k, v, b",
            [
                "phi_q, phi_k = F.softplus(q), F.softplus(k)",
                "w = (phi_q @ phi_k.transpose(-2, -1)).tril()",
                "o = (w @ v) / w.sum(-1, keepdim=True).clamp_min(1e-6)",
            ],
        ),
        "diag_scan": (
            "q, k, v, b",
            [
                *dist,
                "a = -F.softplus(q)",
                "p = a.cumsum(dim=-2)",
                "w = (p[:, :, None] - p[:, None, :]).masked_fill(d[..., None] < 0, -torch.inf).exp()",
                "o = (w * (k * v)[:, None, :, :]).sum(-2)",
            ],
        ),
        "delta_chunk": (
            "q, k, v, b",
            [
                "k = F.normalize(k, dim=-1)",
                "state = q.new_zeros(q.shape[0], q.shape[-1], v.shape[-1])",
                "outputs = []",
                "for t in range(q.shape[-2]):",
                "    kt = k[:, t, :]",
                "    vt = v[:, t, :]",
                "    pred = (kt[:, :, None] * state).sum(-2)",
                "    dv = (vt - pred) * b[:, t, :].sigmoid()",
                "    state = state + kt[:, :, None] * dv[:, None, :]",
                "    outputs.append((q[:, t, :, None] * state).sum(-2))",
                "o = torch.stack(outputs, dim=1)",
            ],
        ),
        "kv_pack": (
            "q, k, v, b",
            [
                "ql, qh = F.normalize(q, dim=-1).chunk(2, -1)",
                "kl, kh = F.normalize(k, dim=-1).chunk(2, -1)",
                "c, s = b[..., ::2].cos(), b[..., ::2].sin()",
                "qr = torch.cat((ql * c - qh * s, qh * c + ql * s), -1)",
                "kr = torch.cat((kl * c - kh * s, kh * c + kl * s), -1)",
                "o = torch.stack((qr, kr, v), dim=-2).flatten(-2)",
                "b = torch.cat((b, b, b), dim=-1)",
                "v = torch.cat((v, k, q), dim=-1)",
            ],
        ),
    }
    tails = {
        "direct": "return o",
        "gated": "return o * b.sigmoid()",
        "residual": "return o + b",
        "silu_residual": "return F.silu(o) + b",
        "square_gate": "return o * v.square()",
        "mixed_gate": "return torch.lerp(o, b, v.sigmoid())",
    }
    for mechanism, tr, tail in product(mechanisms, transforms, tails):
        args, body = mechanisms[mechanism]
        if mechanism == "gqa" and tail in {"square_gate", "mixed_gate"}:
            continue
        if mechanism == "gqa" and tr == "rotary_qk":
            continue
        if mechanism == "diag_scan":
            dims = ((160, 96, 40), (192, 72, 48))
        elif mechanism == "delta_chunk":
            dims = ((4096, 8, 16), (3072, 12, 16))
        elif mechanism == "kv_pack":
            dims = ((256, 128, 64), (160, 160, 64))
        else:
            dims = ((80, 192, 48), (64, 224, 64))
        shapes = []
        for n, s, d in dims:
            q_shape = (n, s, d)
            kv_shape = (n // 2 if mechanism == "gqa" else n, s, d)
            shapes.append(
                [_tensor(q_shape), _tensor(kv_shape), _tensor(kv_shape), _tensor(q_shape)]
            )
        yield _synth_task(
            "train",
            f"sequence_{mechanism}",
            f"{tr}_{tail}",
            args,
            [*transforms[tr], *body, tails[tail]],
            shapes,
        )


def _routing_tasks() -> Iterable[dict[str, Any]]:
    pre = {
        "add": "z = x + b",
        "silu": "z = F.silu(x) + b",
        "gated": "z = x * b.sigmoid() + b",
        "clamped": "z = (x + b).clamp(-2, 2)",
        "square": "z = x * x.sigmoid() + b.tanh()",
        "affine": "z = (x + b) * (1 + b.square())",
    }
    base = {
        "int8": [
            "a = z.unflatten(-1, (-1, 64))",
            "s = a.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 127",
            "q = (a / s).round().clamp(-127, 127).to(torch.int8)",
            "o = (q.to(a.dtype) * s).flatten(-2)",
        ],
        "fp8": [
            "a = z.unflatten(-1, (-1, 64))",
            "s = a.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 448",
            "q = (a / s).float().clamp(-448, 448).to(torch.float8_e4m3fn)",
            "o = (q.to(a.dtype) * s).flatten(-2)",
        ],
        "softmax_router": [
            "l = z.softmax(dim=-1)",
            "w, i = l.topk(4, dim=-1)",
            "w = w / w.sum(-1, keepdim=True)",
            "o = w * a.gather(-1, i)",
        ],
        "sigmoid_router": [
            "l = z.sigmoid()",
            "w, i = l.topk(6, dim=-1)",
            "w = w / w.sum(-1, keepdim=True)",
            "counts = F.one_hot(i, z.shape[-1]).sum((0, 1)).to(z.dtype)",
            "o = w * a.gather(-1, i) * (1 + counts[i] / z.shape[0])",
        ],
        "permute_combine": [
            "choice = z.topk(4, dim=-1).indices",
            "order = i.gather(-1, choice)",
            "t = a.gather(-1, order)",
            "o = t * z.gather(-1, choice).softmax(dim=-1)",
        ],
        "block_sparse": [
            "src = z.unflatten(-1, (-1, 16))",
            "order = i[:, :src.shape[-2], None].expand_as(src)",
            "out = src.gather(1, order) * a.unflatten(-1, (-1, 16)).sigmoid()",
            "o = torch.zeros_like(src).scatter(1, order, out).flatten(-2)",
        ],
    }
    tails = {
        "direct": "return o",
        "row_sum": "return o.sum(-1)",
        "energy": "return o.square().mean(-1)",
        "norm": "return F.normalize(o, dim=-1)",
        "silu": "return F.silu(o)",
        "amax": "return o.abs().amax(-1)",
    }
    for mechanism, p, tail in product(base, pre, tails):
        dims = (
            ((4096, 128), (3072, 192))
            if "router" in mechanism or mechanism == "permute_combine"
            else ((4096, 1024), (3072, 1536))
        )
        shapes = [
            [
                _tensor((n, d)),
                _tensor((d,)),
                _tensor((n, d)),
                _tensor((n, d), "int64", "block_permutation", blocks=d // 16)
                if mechanism == "block_sparse"
                else _tensor((n, d), "int64", "indices", high=d),
            ]
            for n, d in dims
        ]
        yield _synth_task(
            "train",
            f"low_precision_{mechanism}",
            f"{p}_{tail}",
            "x, b, a, i",
            [pre[p], *base[mechanism], tails[tail]],
            shapes,
            oracle_atol=0.15 if mechanism in {"fp8", "int8"} else 3e-4,
            oracle_rtol=0.02 if mechanism in {"fp8", "int8"} else 0.002,
        )


def _token_movement_tasks() -> Iterable[dict[str, Any]]:
    pre = {
        "residual": ["z = x + r"],
        "highway": ["z = torch.lerp(x, r, r.sigmoid())"],
        "rms": ["z = x + r", "z = z * (z.square().mean(-1, keepdim=True) + 1e-5).rsqrt()"],
    }
    activations = {
        "silu": "F.silu(p)",
        "gelu": "F.gelu(p, approximate='tanh')",
        "relu2": "p.relu().square()",
    }
    tails = {
        "combine": "return y",
        "residual": "return y + r",
        "dual_output": "return y, packed",
    }
    for stem, activation, tail, gate in product(pre, activations, tails, ("sigmoid", "softmax")):
        weights = (
            ["gate = scores.softmax(-1)"]
            if gate == "softmax"
            else ["gate = scores.sigmoid()", "gate = gate / gate.sum(-1, keepdim=True)"]
        )
        lines = [
            *pre[stem],
            "routes = z[:, None, :].expand(-1, 2, -1).reshape_as(bias)",
            "packed = torch.empty_like(routes).index_copy(0, slots, routes)",
            "p = packed + bias",
            f"packed = ({activations[activation]}) * gain",
            "unpacked = packed.index_select(0, slots).reshape(x.shape[0], 2, x.shape[1])",
            *weights,
            "y = (unpacked * gate[:, :, None]).sum(1)",
            tails[tail],
        ]
        specs = [
            [
                _tensor((n, d)),
                _tensor((n, d)),
                _tensor((2 * n, d)),
                _tensor((2 * n, d)),
                _tensor((2 * n,), "int64", "permutation"),
                _tensor((n, 2)),
            ]
            for n, d in ((4096, 1024), (3584, 768))
        ]
        yield _synth_task(
            "train",
            "expert_major_token_permutation",
            f"{stem}_{activation}_{tail}_{gate}",
            "x, r, bias, gain, slots, scores",
            lines,
            specs,
        )


def _latent_prefill_tasks() -> Iterable[dict[str, Any]]:
    pre = {
        "scaled": ["q = q * 0.125", "k = kv[:, None] * 0.5"],
        "normalized": ["q = F.normalize(q, dim=-1)", "k = F.normalize(kv[:, None], dim=-1)"],
        "bounded": ["q = q.tanh()", "k = kv[:, None].tanh()"],
    }
    masks = {"causal": "dist < 0", "window": "(dist < 0) | (dist >= 32)"}
    tails = {
        "direct": "return o",
        "gated": "return o * b.sigmoid()",
        "residual": "return o + b",
        "silu_residual": "return F.silu(o) + b",
    }
    shapes = [
        [_tensor((n, s, 2 * d)), _tensor((n // 2, s, 2 * d)), _tensor((n, s, d))]
        for n, s, d in ((80, 192, 32), (64, 224, 32))
    ]
    for mask, transform, tail in product(masks, pre, tails):
        lines = [
            "q = q.unflatten(0, (kv.shape[0], 2))",
            *pre[transform],
            "qc, qp = q.chunk(2, dim=-1)",
            "kc, kp = k.chunk(2, dim=-1)",
            "latent, _ = kv[:, None].chunk(2, dim=-1)",
            "s = (qc @ kc.transpose(-2, -1) + qp @ kp.transpose(-2, -1)) / math.sqrt(q.shape[-1])",
            "i = torch.arange(q.shape[-2], device=q.device)",
            "dist = i[:, None] - i[None, :]",
            f"prob = s.masked_fill({masks[mask]}, -torch.inf).softmax(-1)",
            "o = (prob @ latent).flatten(0, 1)",
            tails[tail],
        ]
        yield _synth_task(
            "train",
            "sequence_latent_prefill",
            f"{mask}_{transform}_{tail}",
            "q, kv, b",
            lines,
            shapes,
        )


def training_candidates() -> list[dict[str, Any]]:
    """Return all AST-deduplicated synthetic fusion-DAG training tasks across the 18 families."""
    builders = (
        _norm_tasks,
        _reduction_tasks,
        _sequence_tasks,
        _routing_tasks,
        _token_movement_tasks,
        _latent_prefill_tasks,
    )
    deduped: dict[str, dict[str, Any]] = {}
    for build in builders:
        for row in build():
            deduped.setdefault(row["graph_sha256"], row)
    return list(deduped.values())


def frontier_tasks() -> list[dict[str, Any]]:
    """Return the 24 custom frontier test tasks (8 families disjoint from synthetic training)."""
    out: list[dict[str, Any]] = []

    def emit(
        family: str,
        cases: dict[str, list[str]],
        args: str,
        common: list[str],
        shapes: list[list[dict[str, Any]]],
        *,
        oracle_atol: float = 3e-4,
        oracle_rtol: float | None = None,
    ) -> None:
        extra: dict[str, object] = {"oracle_rtol": oracle_rtol} if oracle_rtol is not None else {}
        for name, end in cases.items():
            out.append(
                _synth_task(
                    "test_64",
                    family,
                    name,
                    args,
                    common + end,
                    shapes,
                    oracle_atol=oracle_atol,
                    **extra,
                )
            )

    emit(
        "paged_kv_decode",
        {
            "bias_lse": ["s = s + bias", "return s.softmax(-1) @ v, s.logsumexp(-1)"],
            "logit_cap": ["s = 5 * (s / 5).tanh()", "return s.softmax(-1) @ v"],
            "prefix_mask": [
                "keep = bias > 0",
                "keep = keep | (torch.arange(s.shape[-1], device=s.device) == 0)",
                "return s.masked_fill(~keep, -torch.inf).softmax(-1) @ v",
            ],
        },
        "q, kc, vc, pages, bias",
        [
            "k = kc[pages].flatten(1, 2)",
            "v = vc[pages].flatten(1, 2)",
            "s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])",
        ],
        [
            [
                _tensor((b, h, d)),
                _tensor((p, 16, d)),
                _tensor((p, 16, d)),
                _tensor((b, t), "int64", "indices", high=p),
                _tensor((b, 1, t * 16)),
            ]
            for b, h, d, p, t in ((32, 16, 64, 512, 64), (24, 24, 64, 768, 96))
        ],
    )
    emit(
        "latent_cache_projection",
        {
            "project_after": [
                "o = s.softmax(-1) @ c",
                "return torch.einsum('bhd,hdr->bhr', o, up)",
            ],
            "with_sink": [
                "s = torch.cat((s, torch.zeros_like(s[..., :1])), -1)",
                "o = s.softmax(-1)[..., :-1] @ c",
                "return torch.einsum('bhd,hdr->bhr', o, up)",
            ],
            "logmeanexp_stats": [
                "p = s.softmax(-1)",
                "o = p @ c",
                "return torch.einsum('bhd,hdr->bhr', o, up), s.logsumexp(-1) - math.log(s.shape[-1])",
            ],
        },
        "q, qr, c, cr, up",
        [
            "s = (q @ c.transpose(-1, -2) + qr @ cr.transpose(-1, -2)) / math.sqrt(q.shape[-1] + qr.shape[-1])"
        ],
        [
            [
                _tensor((b, h, d)),
                _tensor((b, h, r)),
                _tensor((b, n, d)),
                _tensor((b, n, r)),
                _tensor((h, d, r)),
            ]
            for b, h, d, n, r in ((24, 24, 96, 512, 32), (16, 32, 128, 768, 48))
        ],
    )
    emit(
        "prefix_attention_merge",
        {
            "joint_lse": [
                "return (p1 @ v1 + p2 @ v2) / (d1 + d2), (d1 + d2).log().squeeze(-1) + m.squeeze(-1)"
            ],
            "segment_mix": [
                "a = (p1 @ v1) / (d1 + d2)",
                "b = (p2 @ v2) / (d1 + d2)",
                "return a * q.sigmoid() + b",
            ],
            "segment_contexts": [
                "return torch.stack((p1 @ v1, p2 @ v2), dim=-2) / (d1 + d2).unsqueeze(-2)"
            ],
        },
        "q, k1, v1, k2, v2",
        [
            "scale = 1 / math.sqrt(q.shape[-1])",
            "s1 = (q @ k1.transpose(-1, -2)) * scale",
            "s2 = (q @ k2.transpose(-1, -2)) * scale",
            "m = torch.maximum(s1.amax(-1, keepdim=True), s2.amax(-1, keepdim=True))",
            "p1, p2 = (s1 - m).exp(), (s2 - m).exp()",
            "d1, d2 = p1.sum(-1, keepdim=True), p2.sum(-1, keepdim=True)",
        ],
        [[_tensor((b, h, 16, d)) for _ in range(5)] for b, h, d in ((64, 16, 64), (40, 24, 64))],
    )
    emit(
        "capacity_constrained_moe",
        {
            "masked_pack": ["return payload * keep[:, None], expert"],
            "overflow_residual": ["return torch.where(keep[:, None], payload, x - payload)"],
            "expert_bias": ["return (payload + shift[expert, None]) * keep[:, None], ranks"],
        },
        "logits, x, score_bias, shift",
        [
            "gate = logits.sigmoid()",
            "expert = (gate + score_bias).argmax(-1)",
            "selection = F.one_hot(expert, logits.shape[-1])",
            "ranks = selection.cumsum(0).gather(1, expert[:, None]).squeeze(1)",
            "keep = ranks < math.ceil(1.25 * logits.shape[0] / logits.shape[-1])",
            "payload = x * gate.gather(1, expert[:, None])",
        ],
        [
            [_tensor((n, e)), _tensor((n, d)), _tensor((e,)), _tensor((e,))]
            for n, e, d in ((8192, 128, 128), (6144, 192, 192))
        ],
    )
    emit(
        "block_scaled_fp8_contract",
        {
            "partial_accumulators": ["return aa @ bb.transpose(-1, -2)"],
            "scaled_output": [
                "return ((aa @ bb.transpose(-1, -2)) * (1 + gain[:, None, None])).sum(0)"
            ],
            "amax_writeback": [
                "o = (aa @ bb.transpose(-1, -2)).sum(0)",
                "return o.tanh(), o.abs().amax(dim=-1)",
            ],
        },
        "a, b, gain",
        [
            "sa = a.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 448",
            "sb = b.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 448",
            "qa = (a / sa).float().clamp(-448, 448).to(torch.float8_e4m3fn).to(a.dtype)",
            "qb = (b / sb).float().clamp(-448, 448).to(torch.float8_e4m3fn).to(b.dtype)",
            "aa = (qa * sa).transpose(0, 1).contiguous()",
            "bb = (qb * sb).transpose(0, 1).contiguous()",
        ],
        [
            [_tensor((n, s, 64)), _tensor((m, s, 64)), _tensor((s,))]
            for n, m, s in ((384, 512, 16), (512, 384, 24))
        ],
        oracle_atol=0.5,
        oracle_rtol=0.05,
    )
    emit(
        "reset_state_scan",
        {
            "selective_output": ["return y * b.sigmoid()"],
            "initial_state": ["return y + decay.exp() * (~reset.cumsum(1).bool()) * h[:, None]"],
            "boundary_checkpoints": ["return y, torch.where(reset, y, torch.zeros_like(y))"],
        },
        "a, x, b, h",
        [
            "reset = b > 1",
            "decay = (-F.softplus(a)).cumsum(1)",
            "segment = reset.to(torch.int32).cumsum(1)",
            "t = torch.arange(x.shape[1], device=x.device)",
            "mask = (segment[:, :, None] == segment[:, None, :]) & (t[:, None, None] >= t[None, :, None])",
            "w = (decay[:, :, None] - decay[:, None, :]).masked_fill(~mask, -torch.inf).exp()",
            "y = (w * x[:, None]).sum(2)",
        ],
        [
            [_tensor((n, 24, d)), _tensor((n, 24, d)), _tensor((n, 24, d)), _tensor((n, d))]
            for n, d in ((512, 128), (384, 192))
        ],
    )
    emit(
        "stateful_delta_across_chunks",
        {
            "final_state": ["return state"],
            "last_query": ["return out"],
            "checkpoint_stream": ["return out, torch.stack(checkpoints, dim=1)"],
        },
        "q, k, v, state",
        [
            "k = F.normalize(k, dim=-1)",
            "checkpoints = []",
            "for c in range(q.shape[1]):",
            "    for t in range(q.shape[2]):",
            "        kt = k[:, c, t]",
            "        val = v[:, c, t]",
            "        err = val - (kt[:, :, None] * state).sum(-2)",
            "        state = state * 0.99 + kt[:, :, None] * (0.5 * err[:, None, :])",
            "    checkpoints.append(state)",
            "out = (q[:, -1, -1, :, None] * state).sum(-2)",
        ],
        [
            [
                _tensor((n, 3, 8, d)),
                _tensor((n, 3, 8, d)),
                _tensor((n, 3, 8, d)),
                _tensor((n, d, d)),
            ]
            for n, d in ((1536, 16), (1216, 24))
        ],
    )
    emit(
        "rotary_cache_write",
        {
            "interleaved_update": [
                "packed = torch.stack((left, right), -1).flatten(-2)",
                "return cache.flatten(0, 1).index_copy(0, slots, packed).reshape_as(cache)",
            ],
            "paired_window": [
                "packed = torch.cat((left, right), -1)",
                "c = cache.flatten(0, 1).index_copy(0, slots, packed)",
                "return c.reshape_as(cache), c[(slots + 16) % c.shape[0]] * q.sigmoid()",
            ],
            "normalized_update": [
                "packed = F.normalize(torch.cat((left, right), -1), dim=-1)",
                "return cache.flatten(0, 1).index_copy(0, slots, packed).reshape_as(cache)",
            ],
        },
        "q, k, cache, slots, phase",
        [
            "angles = (slots % 8192).to(k.dtype)[:, None] * (phase[::2].sigmoid() / 8192)",
            "a, b = k.chunk(2, -1)",
            "s, c = angles.sin(), angles.cos()",
            "left, right = a * c - b * s, b * c + a * s",
        ],
        [
            [
                _tensor((n, d)),
                _tensor((n, d)),
                _tensor((p, 16, d)),
                _tensor((n,), "int64", "permutation"),
                _tensor((d,)),
            ]
            for n, d, p in ((8192, 128, 512), (6144, 192, 384))
        ],
    )
    return out


def kb_family(level: int, stem: str) -> str:
    """Group closely related KernelBench primitives/architectures into one leakage-audit family."""
    ident, name = stem.split("_", 1)
    if level == 2:
        ops = name.replace("Matmul", "Gemm").replace("Conv2D", "Conv2d")
        return f"kernelbench/L2/{ops}"
    groups = L1_GROUPS if level == 1 else L3_GROUPS
    i = int(ident)
    representative = next((min(group) for group in groups if i in group), i)
    return f"kernelbench/L{level}/{representative}"


def _kb_shape_overrides(level: int, ident: int) -> list[dict[str, Any]]:
    if level == 3:
        size = L3_BATCH[ident]
        overrides: list[dict[str, Any]] = [
            {"batch_size": size},
            {"batch_size": max(1, size // 2)},
        ]
        extras = {
            2: {"input_size": 2048, "hidden_layer_sizes": [6144, 6144], "output_size": 4096},
            34: {"sequence_length": 32},
            45: {"height": 32, "width": 32},
        }.get(ident, {})
        if ident == 9:
            overrides = [
                {**shape, "input_shape": [shape["batch_size"], 3, 224, 224]} for shape in overrides
            ]
        return [{**shape, **extras} for shape in overrides]
    if level == 1:
        adapted: dict[str, Any] = {}
        if ident in {19, 21, 22, 23, 25, 26, 27, 29, 30, 31, 32}:
            adapted = {"batch_size": 2048, "dim": 8192}
        elif ident == 5:
            adapted = {"M": 4096, "N": 4096}
        elif ident in {33, 34, 36, 37, 47, 49}:
            adapted = {"batch_size": 16, "dim1": 384, "dim2": 512}
        elif ident == 41:
            adapted = {"batch_size": 8, "sequence_length": 4096}
        elif ident == 44:
            adapted = {"batch_size": 8, "input_length": 4096}
        elif ident in {89, 94, 96}:
            adapted = {"batch_size": 2048, "input_shape": [4096]}
        elif ident == 95:
            adapted = {"batch_size": 4096}
        elif ident == 100:
            adapted = {"batch_size": 4096, "input_shape": [4096]}
        elif ident == 97:
            adapted = {"batch_size": 4, "num_heads": 16, "embedding_dimension": 128}
        return [adapted]
    adapted_l2: dict[str, Any] = {}
    if ident in {2, 5, 8, 10, 16, 21, 25, 36, 54, 58, 78, 90, 93, 96}:
        adapted_l2 = {"batch_size": 4, "height": 32, "width": 32}
    elif ident == 49:
        adapted_l2 = {"batch_size": 4, "D": 16, "H": 32, "W": 32}
    if ident == 9:
        adapted_l2 = {"subtract_value": 0.05}
    if ident == 36:
        adapted_l2 |= {"height": 8, "width": 16}
    if ident == 93:
        adapted_l2 |= {"add_value": 0.02}
    return [adapted_l2]


def load_kernelbench_split(
    kernelbench_dir: str | Path,
    split: str,
    picks: Mapping[int, set[int]] | None = None,
) -> list[dict[str, Any]]:
    """Load KernelBench tasks from a local checkout (level1/, level2/, level3/)."""
    kb_root = Path(kernelbench_dir)
    if (kb_root / "KernelBench").is_dir():
        kb_root = kb_root / "KernelBench"
    selected = picks or (DEV_KB_IDS if split == "dev" else TEST_KB_IDS)
    rows: list[dict[str, Any]] = []
    for level, ids in selected.items():
        level_dir = kb_root / f"level{level}"
        if not level_dir.is_dir():
            raise FileNotFoundError(f"KernelBench level{level} directory not found at {level_dir}")
        for path in sorted(level_dir.glob("*.py")):
            ident = int(path.stem.split("_", 1)[0])
            if ident not in ids:
                continue
            extra: dict[str, Any] = {}
            if level == 3 and ident == 48:
                extra["parameter_transforms"] = {"A": "negative_softplus"}
            rows.append(
                make_record(
                    pid=f"L{level}/{path.stem}",
                    family=kb_family(level, path.stem),
                    name=path.stem,
                    split=split,
                    level=f"L{level}",
                    origin="kernelbench",
                    tier="hybrid" if level == 3 else "strict",
                    code=path.read_text(encoding="utf-8"),
                    source=f"https://github.com/ScalingIntelligence/KernelBench/tree/{KERNELBENCH_REVISION}",
                    shapes=_kb_shape_overrides(level, ident),
                    **extra,
                )
            )
        found = sum(row["level"] == f"L{level}" for row in rows)
        if found != len(ids):
            raise ValueError(f"Expected {len(ids)} L{level} tasks in {level_dir}, found {found}")
    return rows


def assert_zero_leakage(splits: Mapping[str, Sequence[dict[str, Any]]]) -> dict[str, Any]:
    """Assert zero overlap across pid, family, code_sha256, graph_sha256, and ref_hash."""
    audit: dict[str, dict[str, list[str]]] = {}
    names = sorted(splits)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            pair = f"{left}/{right}"
            audit[pair] = {}
            for key in LEAKAGE_KEYS:
                overlap = sorted(
                    {str(r[key]) for r in splits[left]} & {str(r[key]) for r in splits[right]}
                )
                if overlap:
                    raise ValueError(
                        f"Split leakage between {left} and {right} on {key}: {overlap[:5]}"
                    )
                audit[pair][key] = overlap
    return audit


def build_splits(kernelbench_dir: str | Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Construct zero-leakage train_candidates, dev, and test_64 splits."""
    splits: dict[str, list[dict[str, Any]]] = {
        "train_candidates": training_candidates(),
    }
    if kernelbench_dir is not None:
        splits["dev"] = load_kernelbench_split(kernelbench_dir, "dev", DEV_KB_IDS)
        splits["test_64"] = [
            *frontier_tasks(),
            *load_kernelbench_split(kernelbench_dir, "test_64", TEST_KB_IDS),
        ]
    else:
        splits["test_64"] = frontier_tasks()
    assert_zero_leakage(splits)
    return splits


def filter_unseen_51(tasks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the 13 historically exposed KernelBench IDs to produce the strictly unseen 51 subset."""
    return [t for t in tasks if t.get("pid") not in HISTORICAL_EXPOSED_TEST_PIDS]


def load_split(split: str, root: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL split (train, train_candidates, dev, or test_64) from `root`."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    base = Path(root)
    path = base / f"{split}.jsonl"
    if not path.is_file() and split == "train":
        candidate = base / "train_candidates.jsonl"
        if candidate.is_file():
            path = candidate
    if not path.is_file():
        raise FileNotFoundError(f"Split {split!r} not found at {path}")
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def save_split(rows: Sequence[dict[str, Any]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8")


def build_stratified_pool_order(
    tasks: Sequence[dict[str, Any]],
    *,
    seed: int = 20261201,
) -> list[str]:
    """Order training PIDs via family-stratified round-robin without replacement."""
    rng = random.Random(seed)
    by_family: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        by_family[str(task.get("family", "default"))].append(str(task["pid"]))
    families = sorted(by_family)
    for fam in families:
        by_family[fam].sort()
        rng.shuffle(by_family[fam])
    rng.shuffle(families)

    ordered: list[str] = []
    idx = {fam: 0 for fam in families}
    while True:
        added = 0
        for fam in families:
            pos = idx[fam]
            if pos < len(by_family[fam]):
                ordered.append(by_family[fam][pos])
                idx[fam] = pos + 1
                added += 1
        if added == 0:
            break
    return ordered


def build_nonrepeating_schedule(
    tasks: Sequence[dict[str, Any]],
    *,
    n_updates: int,
    problems_per_update: int,
    seed: int = 20261201,
) -> tuple[list[list[str]], list[str]]:
    """Return (per_update_schedule, dapo_reserve) with zero repeats when pool size permits."""
    ordered = build_stratified_pool_order(tasks, seed=seed)
    needed = n_updates * problems_per_update
    if len(ordered) >= needed:
        primary = ordered[:needed]
        reserve = ordered[needed:]
    else:
        primary = list(ordered)
        cycle = 1
        while len(primary) < needed:
            primary.extend(build_stratified_pool_order(tasks, seed=seed + cycle))
            cycle += 1
        primary = primary[:needed]
        reserve = build_stratified_pool_order(tasks, seed=seed + cycle + 100)
    schedule = [
        primary[i * problems_per_update : (i + 1) * problems_per_update] for i in range(n_updates)
    ]
    return schedule, reserve


def dataset_fingerprint(tasks: Sequence[dict[str, Any]]) -> str:
    payload = canonical_json(sorted((str(t["pid"]), str(t.get("ref_hash", ""))) for t in tasks))
    return sha256_hex(payload)[:16]


def extract_reference_arg_names(code: str) -> list[str]:
    """Extract parameter names from `def reference(...)` or `Model.forward(...)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "reference":
            return [arg.arg for arg in node.args.args]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    names = [arg.arg for arg in item.args.args if arg.arg != "self"]
                    if names:
                        return names
    return []


def format_primary_shape_spec(task: Mapping[str, Any]) -> str:
    """Format only the primary shape specification for the prompt, withholding held-out shapes."""
    shapes = task.get("shapes") or []
    if not shapes:
        return ""
    primary = shapes[0].get("spec")
    if task.get("origin") == "kernelbench":
        overrides = dict(task.get("adapter") or {})
        if isinstance(primary, dict):
            overrides.update(primary)
        if not overrides:
            return ""
        parts = [f"{k}={v}" for k, v in sorted(overrides.items())]
        return "Primary benchmark dimension overrides: " + ", ".join(parts)
    if isinstance(primary, list) and primary:
        arg_names = extract_reference_arg_names(str(task.get("code", "")))
        lines = [
            "Primary input tensor specifications (held-out shapes with different dimensions will also be verified):"
        ]
        for i, item in enumerate(primary):
            name = arg_names[i] if i < len(arg_names) else f"arg{i}"
            shape = list(item["shape"])
            dtype = item.get("dtype", "float32")
            kind = item.get("kind", "normal")
            extra = f", range [0, {item['high']})" if "high" in item else ""
            if "blocks" in item:
                extra += f", active_blocks={item['blocks']}"
            lines.append(f"  - `{name}`: shape={shape}, dtype=torch.{dtype} ({kind}{extra})")
        return "\n".join(lines)
    return ""


def _apply_int_overrides(src: str, overrides: Mapping[str, Any]) -> str:
    if not overrides:
        return src
    tree = ast.parse(src)
    changed = False
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in overrides
        ):
            val = overrides[node.targets[0].id]
            if isinstance(val, int) and not isinstance(val, bool):
                node.value = ast.Constant(int(val))
                changed = True
    if not changed:
        return src
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def materialize_problem_source(task: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return executable `(problem_src, heldout_overrides)` for any synthetic or KernelBench task."""
    shapes = task.get("shapes") or []
    if task.get("origin") == "kernelbench":
        adapter = dict(task.get("adapter") or {})
        primary = dict(adapter)
        if shapes and isinstance(shapes[0].get("spec"), dict):
            primary.update(shapes[0]["spec"])
        problem_src = _apply_int_overrides(str(task["code"]), primary)
        heldout: list[dict[str, Any]] = []
        for s in shapes[1:]:
            if isinstance(s.get("spec"), dict):
                ov = dict(adapter)
                ov.update(s["spec"])
                heldout.append(ov)
        return problem_src, heldout

    specs = [s["spec"] for s in shapes]
    if not specs:
        raise ValueError(f"Task {task.get('pid')} has no shape specifications")
    specs_json = json.dumps(specs, sort_keys=True)
    helper = f"""
SHAPE_INDEX = 0
_SYNTH_SPECS = {specs_json}

def get_inputs():
    spec = _SYNTH_SPECS[SHAPE_INDEX]
    out = []
    for item in spec:
        shape = tuple(item["shape"])
        kind = item.get("kind", "normal")
        dtype = getattr(torch, item.get("dtype", "float32"))
        if kind == "indices":
            val = torch.randint(int(item["high"]), shape)
        elif kind in ("mask", "dropout"):
            thresh = 0.2 if kind == "dropout" else 0.35
            val = torch.rand(shape) >= thresh
        elif kind == "block_permutation":
            keys = torch.rand((shape[0], int(item["blocks"])))
            val = torch.nn.functional.pad(keys.argsort(-1), (0, shape[1] - int(item["blocks"])))
        elif kind == "permutation":
            val = torch.randperm(shape[0])
        elif kind == "uniform":
            val = torch.rand(shape)
        else:
            val = torch.randn(shape)
        out.append(val.to(dtype))
    return out
"""
    return str(task["code"]).rstrip() + "\n" + helper, [
        {"SHAPE_INDEX": i} for i in range(1, len(specs))
    ]


def load_reference_module(task: Mapping[str, Any]) -> ModuleType:
    """Compile and cache the reference module for `task`."""
    name = "reference_" + str(task["code_sha256"])
    with _REFERENCE_LOCK:
        if name not in sys.modules:
            module = ModuleType(name)
            module.__file__ = f"<{task['pid']}>"
            code = str(task["code"])
            linecache.cache[module.__file__] = (
                len(code),
                None,
                code.splitlines(True),
                module.__file__,
            )
            sys.modules[name] = module
            try:
                exec(compile(code, module.__file__, "exec"), module.__dict__)
            except BaseException:
                del sys.modules[name]
                del linecache.cache[module.__file__]
                raise
        return sys.modules[name]


def build_case(
    task: Mapping[str, Any],
    shape_key: str,
    seed: int,
    device: str = "cuda",
    *,
    inputs_only: bool = False,
) -> tuple[object, ...]:
    """Instantiate `(model, inputs)` (or `inputs` only) for a task and shape key on `device`."""
    # PyTorch is optional in CPU-only test environments.
    import torch

    spec = next(shape["spec"] for shape in task["shapes"] if shape["shape_key"] == shape_key)
    ref = load_reference_module(task)
    if task.get("origin") == "kernelbench":
        with _REFERENCE_LOCK, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            overrides = dict(task.get("adapter") or {}) | dict(spec)
            previous = {key: getattr(ref, key) for key in overrides}
            try:
                for key, value in overrides.items():
                    setattr(ref, key, value)
                model = None if inputs_only else ref.Model(*ref.get_init_inputs())
                if model is not None:
                    with torch.no_grad():
                        for key, transform in (task.get("parameter_transforms") or {}).items():
                            if transform != "negative_softplus":
                                raise ValueError(f"Unknown parameter transform: {transform}")
                            param = model.get_parameter(key)
                            param.copy_(-torch.nn.functional.softplus(param))
                inputs = tuple(
                    x.to(device) if isinstance(x, torch.Tensor) else x for x in ref.get_inputs()
                )
            finally:
                for key, value in previous.items():
                    setattr(ref, key, value)
        if inputs_only or model is None:
            return inputs
        return (model.eval().to(device), inputs)

    rng = torch.Generator(device=device).manual_seed(seed)
    tensors = []
    for item in spec:
        shape = tuple(item["shape"])
        kind = item.get("kind", "normal")
        dtype = getattr(torch, item.get("dtype", "float32"))
        if kind == "indices":
            val = torch.randint(int(item["high"]), shape, device=device, generator=rng)
        elif kind in ("mask", "dropout"):
            thresh = 0.2 if kind == "dropout" else 0.35
            val = torch.rand(shape, device=device, generator=rng) >= thresh
        elif kind == "block_permutation":
            keys = torch.rand((shape[0], int(item["blocks"])), device=device, generator=rng)
            val = torch.nn.functional.pad(keys.argsort(-1), (0, shape[1] - int(item["blocks"])))
        elif kind == "permutation":
            val = torch.randperm(shape[0], device=device, generator=rng)
        elif kind == "uniform":
            val = torch.rand(shape, device=device, generator=rng)
        else:
            val = torch.randn(shape, device=device, generator=rng)
        tensors.append(val.to(dtype))
    return tuple(tensors) if inputs_only else (ref.Model().eval().to(device), tuple(tensors))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export zero-leakage GPU kernel RL task splits.")
    parser.add_argument(
        "--export-dir", type=Path, required=True, help="Output directory for JSONL splits."
    )
    parser.add_argument(
        "--kernelbench-dir",
        type=Path,
        default=None,
        help="Optional local KernelBench checkout to export full dev (24) and test_64 (64) splits.",
    )
    args = parser.parse_args()
    splits = build_splits(args.kernelbench_dir)
    for name, rows in splits.items():
        save_split(rows, args.export_dir / f"{name}.jsonl")
    summary = {
        name: {
            "count": len(rows),
            "families": len(Counter(r["family"] for r in rows)),
            "fingerprint": dataset_fingerprint(rows),
        }
        for name, rows in splits.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
