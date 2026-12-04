"""Battle-hardened Triton Kernel Verifier v3 with randomized norm-affine checking.

Key guarantees:
  1. Static AST allowlist/denylist + runtime TorchDispatchMode policing (strict / hybrid).
  2. Correctness against native FP32/BF16 reference AND FP64 oracle across:
     prompt normal, prompt HDR (4x), randomized norm affine (gamma/beta on LayerNorm,
     GroupNorm, BatchNorm, InstanceNorm, RMSNorm), a second model seed, and held-out shapes.
  3. Paired L2-flushed, device-synchronized wall timing against eager PyTorch and
     `torch.compile(mode="max-autotune-no-cudagraphs")` (plus CUDA-graph `max-autotune`).
  4. Analytical HBM/compute roofline + Triton binary register/spill/occupancy/PTX telemetry
     (properly unwrapping `@triton.autotune` wrappers).
  5. Strict `valid == True` required for any `beats_compile` win flag or nonzero reward,
     plus a double independent re-verification confirmation helper (`confirmed_win`).
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import math
import os
import random
import re
import secrets
import subprocess
import sys
import tempfile
import time
import traceback
import types
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from tasks import COMPILE_MODE, materialize_problem_source

PROTOCOL_VERSION = "gpu-kernel-verify-v3.1"
MARGIN = 1.05
HYBRID_MIN_CUSTOM_SHARE = 0.05
COMPILE_SATURATION_LOG2 = 2.0
HDR_SCALE = 4.0
LAUNCH_BOUND_BUSY_FRAC = 0.5
MEMORY_BOUND_BW_FRAC = 0.5
FP32_LANES_PER_SM = 128
MAX_BLOCKS_PER_SM = 32
TOKEN_BUDGET = 400
CHARS_PER_TOKEN = 3.0
CLOSING_INSTRUCTION = "Reply with one complete ```python block containing the whole module."

FeedbackMode = Literal["roofline", "timing_only"]

# Normalization modules whose default init sets weight=1 and bias=0, hiding affine indexing bugs.
NORM_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "GroupNorm",
        "LayerNorm",
        "RMSNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "SyncBatchNorm",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
    }
)

MOVEMENT_OPS: frozenset[str] = frozenset(
    {
        "empty",
        "empty_like",
        "empty_strided",
        "new_empty",
        "new_empty_strided",
        "zeros",
        "zeros_like",
        "new_zeros",
        "ones",
        "ones_like",
        "new_ones",
        "full",
        "full_like",
        "new_full",
        "scalar_tensor",
        "arange",
        "fill_",
        "zero_",
        "view",
        "_unsafe_view",
        "reshape",
        "_reshape_alias",
        "as_strided",
        "t",
        "transpose",
        "permute",
        "expand",
        "expand_as",
        "squeeze",
        "unsqueeze",
        "flatten",
        "unflatten",
        "select",
        "slice",
        "narrow",
        "split",
        "split_with_sizes",
        "chunk",
        "unbind",
        "alias",
        "detach",
        "lift_fresh",
        "view_as",
        "contiguous",
        "clone",
        "copy_",
        "_to_copy",
        "to",
        "resize_",
        "cat",
        "stack",
        "movedim",
        "diagonal",
        "_local_scalar_dense",
        "item",
        "sym_size",
        "sym_stride",
        "sym_numel",
        "is_same_size",
        "unfold",
        "as_strided_",
        "squeeze_",
        "unsqueeze_",
        "transpose_",
        "t_",
        "view_as_real",
        "view_as_complex",
        "_assert_tensor_metadata",
        "promote_types",
        "result_type",
        "can_cast",
    }
)

LIB_FAMILIES: dict[str, frozenset[str]] = {
    "gemm": frozenset(
        {
            "mm",
            "addmm",
            "bmm",
            "baddbmm",
            "matmul",
            "linear",
            "addmv",
            "mv",
            "dot",
            "einsum",
            "tensordot",
        }
    ),
    "conv": frozenset(
        {
            "convolution",
            "_convolution",
            "cudnn_convolution",
            "cudnn_convolution_transpose",
            "convolution_overrideable",
            "conv1d",
            "conv2d",
            "conv3d",
            "conv_transpose1d",
            "conv_transpose2d",
            "conv_transpose3d",
        }
    ),
    "rnn": frozenset(
        {"_cudnn_rnn", "_cudnn_rnn_flatten_weight", "lstm", "gru", "rnn_tanh", "rnn_relu", "set_"}
    ),
}
VENDOR_GEMM_CONV_OPS: frozenset[str] = frozenset().union(*LIB_FAMILIES.values())
TIER_ALLOWED: dict[str, frozenset[str]] = {
    "strict": MOVEMENT_OPS,
    "hybrid": MOVEMENT_OPS | VENDOR_GEMM_CONV_OPS,
}

MOVEMENT_KERNEL_RE = re.compile(
    r"Memcpy|Memset|FillFunctor|fill_kernel|copy_kernel|CatArrayBatchedCopy|direct_copy|"
    r"unrolled_elementwise_kernel<at::native::(?:\(anonymous namespace\)::)?(?:copy|fill)|"
    r"elementwise_kernel<.*(?:copy|Fill|fill)|arange|ZeroFunctor|zero_",
    re.IGNORECASE,
)
INDUCTOR_KERNEL_RE = re.compile(r"^triton_(poi|red|per|tem|for)_", re.IGNORECASE)

PEAK_BW_GBPS: dict[str, float] = {
    "L4": 300.0,
    "A10": 600.0,
    "A10G": 600.0,
    "L40S": 864.0,
    "A100": 2039.0,
    "H100": 3350.0,
    "H200": 4800.0,
    "B200": 8000.0,
    "B300": 8000.0,
    "T4": 320.0,
}
PEAK_TFLOPS: dict[str, dict[str, float]] = {
    "H100": {
        "fp64": 33.5,
        "fp32": 66.9,
        "tf32": 494.7,
        "bf16": 989.4,
        "fp16": 989.4,
        "fp8": 1978.9,
    },
    "H200": {
        "fp64": 33.5,
        "fp32": 66.9,
        "tf32": 494.7,
        "bf16": 989.4,
        "fp16": 989.4,
        "fp8": 1978.9,
    },
    "B200": {
        "fp64": 37.0,
        "fp32": 74.4,
        "tf32": 1100.0,
        "bf16": 2250.0,
        "fp16": 2250.0,
        "fp8": 4500.0,
    },
}
GPU_FAMILIES = ("B300", "B200", "H200", "H100", "A100", "L40S", "L4", "A10G", "A10", "T4")

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "torch",
        "triton",
        "math",
        "typing",
        "functools",
        "dataclasses",
        "itertools",
        "collections",
        "numbers",
        "enum",
        "__future__",
    }
)
BANNED_PREFIXES: tuple[str, ...] = (
    "torch._",
    "torch.compiler",
    "torch.compile",
    "torch.library",
    "torch.overrides",
    "torch.ops",
    "torch.fx",
    "torch.export",
    "torch.jit",
    "torch.package",
    "torch.utils._",
    "torch.utils.hooks",
    "torch.utils.benchmark",
    "torch.utils.data",
    "torch.utils.checkpoint",
    "torch.multiprocessing",
    "torch.distributed",
    "torch.hub",
    "torch.load",
    "torch.save",
    "torch.testing",
    "torch.profiler",
    "torch.autograd.profiler",
    "torch.autograd.graph",
    "torch.autograd.forward_ad",
    "torch.nn.utils",
    "torch.backends",
    "torch.set_",
    "torch.use_deterministic_algorithms",
    "torch.manual_seed",
    "torch.seed",
    "torch.initial_seed",
    "torch.get_rng_state",
    "torch.random",
    "torch.Generator",
    "torch.cuda._",
    "torch.cuda.Stream",
    "torch.cuda.ExternalStream",
    "torch.cuda.stream",
    "torch.cuda.streams",
    "torch.cuda.set_stream",
    "torch.cuda.Event",
    "torch.cuda.graph",
    "torch.cuda.graphs",
    "torch.cuda.CUDAGraph",
    "torch.cuda.make_graphed_callables",
    "torch.cuda.manual_seed",
    "torch.cuda.seed",
    "torch.cuda.set_rng_state",
    "torch.cuda.get_rng_state",
    "torch.cuda.caching_allocator",
    "torch.cuda.memory",
    "torch.cuda.set_sync_debug_mode",
    "torch.cuda.cudart",
    "torch.cuda.jiterator",
    "torch.cuda.tunable",
    "torch.cuda.set_per_process_memory_fraction",
    "torch.cuda.nvtx",
    "torch.utils.cpp_extension.load",
    "torch.utils.cpp_extension.CUDAExtension",
    "torch.utils.cpp_extension.CppExtension",
    "torch.utils.cpp_extension.BuildExtension",
    "triton.testing",
    "triton.tools",
    "triton.knobs",
    "triton.compiler",
    "triton.compile",
    "triton.runtime.cache",
    "triton.runtime.jit.JITFunction",
    "triton.runtime.autotuner.Autotuner",
    "typing.get_type_hints",
    "typing.ForwardRef",
    "typing.evaluate_forward_ref",
    "functools.partialmethod",
    "dataclasses.make_dataclass",
)
ALLOWED_EXACT: frozenset[str] = frozenset(
    {"torch.utils.cpp_extension.load_inline", "torch.cuda.synchronize"}
)
BANNED_BUILTINS: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "open",
        "__import__",
        "globals",
        "locals",
        "vars",
        "setattr",
        "delattr",
        "getattr",
        "breakpoint",
        "input",
        "exit",
        "quit",
        "help",
        "memoryview",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__file__",
        "__cached__",
        "copyright",
        "credits",
    }
)
ALLOWED_DUNDERS: frozenset[str] = frozenset({"__init__", "__name__"})
BANNED_ATTRS: frozenset[str] = frozenset(
    {
        "f_back",
        "f_locals",
        "f_globals",
        "f_code",
        "f_builtins",
        "f_trace",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "tb_frame",
        "tb_next",
        "co_code",
        "co_consts",
        "record_stream",
        "set_",
        "untyped_storage",
        "storage",
        "_cdata",
        "load_binary",
        "get_type_hints",
        "register_forward_hook",
        "register_forward_pre_hook",
    }
)
BANNED_BASES: tuple[str, ...] = ("Tensor", "DispatchMode", "FunctionMode")
PY_SOURCE_PATTERNS: dict[str, str] = {
    r"(?i)\binductor\b|_dynamo": "torch.compile / inductor fallbacks are not allowed",
    r"(?i)\bctypes\b|\bsubprocess\b|\bimportlib\b|\bpickle\b|\bmarshal\b|\bsys\.modules\b": (
        "interpreter escape modules are not allowed"
    ),
    r"(?i)\bthreading\b|\bmultiprocessing\b|\basyncio\b": "threads/processes are not allowed",
    r"(?i)\bnvrtc\b|\bcupy\b|\bnumba\b|\bpycuda\b|cuda\.bindings|cuda\.core": (
        "other JIT/vendor runtimes are not allowed"
    ),
}
VENDOR_KERNEL_NAME_RE = re.compile(
    r"^(sm\d+_|ampere_|volta_|turing_|hopper_|cutlass|cudnn|xmma|gemm|gemv|cublas|at_|triton_(poi|red|per|tem)_)",
    re.IGNORECASE,
)

_PTX_MEM_RE = re.compile(r"\b(ld|st)\.global((?:\.[A-Za-z0-9_:]+)*)")
_PTX_TYPE_RE = re.compile(r"\.([bfsu])(8|16|32|64|128)\b")
_PTX_VEC_RE = re.compile(r"\.v(2|4|8)\b")
_PTX_LOCAL_RE = re.compile(r"\b(ld|st)\.local\b")
_PTX_TC_RE = re.compile(r"\b(wgmma\.mma_async|tcgen05\.mma|mma\.sync)\b")
_PTX_ASYNC_RE = re.compile(r"\bcp\.async(\.bulk)?\b")


def op_name(func: object) -> str:
    schema = getattr(func, "_schema", None)
    name = schema.name if schema is not None else str(func)
    return name.split("::", 1)[-1] if name.startswith("aten::") else name


def disallowed_ops(
    ops: set[str],
    tier: str,
    lib_families: set[str] | None = None,
) -> list[str]:
    """Return PyTorch ops dispatched in `forward()` outside the allowed tier policy."""
    allowed = set(TIER_ALLOWED[tier])
    if tier == "hybrid" and lib_families is not None:
        allowed = set(MOVEMENT_OPS).union(*(LIB_FAMILIES[f] for f in lib_families))
    return sorted(o for o in ops if o not in allowed)


def lib_families_of(ops: set[str]) -> set[str]:
    return {fam for fam, members in LIB_FAMILIES.items() if ops & members}


def gpu_family(name: str) -> str:
    up = (name or "").upper().replace(" ", "")
    return next((key for key in GPU_FAMILIES if key in up), name or "")


# ------------------------------------------------------------------ Static AST check
@dataclass
class StaticReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    triton_kernels: list[str] = field(default_factory=list)
    uses_load_inline: bool = False
    defines_model_new: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": self.violations,
            "triton_kernels": self.triton_kernels,
            "uses_load_inline": self.uses_load_inline,
            "defines_model_new": self.defines_model_new,
        }


def _matches_prefix(path: str, prefix: str) -> bool:
    if prefix.endswith(("_", ".")):
        return path.startswith(prefix)
    return path == prefix or path.startswith(prefix + ".")


def _banned_path(path: str) -> bool:
    if path in ALLOWED_EXACT:
        return False
    return any(_matches_prefix(path, p) for p in BANNED_PREFIXES)


def _dotted(node: ast.AST) -> tuple[str | None, list[str]]:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return node.id, list(reversed(parts))
    return None, list(reversed(parts))


def check_source(src: str, *, triton_only: bool = True) -> StaticReport:
    """Enforce import allowlist, anti-escape rules, `ModelNew`, and `@triton.jit` presence."""
    violations: list[str] = []
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return StaticReport(False, [f"syntax error: {exc.msg} (line {exc.lineno})"])

    identifiers = " ".join(
        [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
        + [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
        + [
            a.name
            for n in ast.walk(tree)
            if isinstance(n, ast.Import | ast.ImportFrom)
            for a in n.names
        ]
        + [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    )
    for pattern, why in PY_SOURCE_PATTERNS.items():
        match = re.search(pattern, identifiers)
        if match:
            violations.append(f"source contains '{match.group(0)}': {why}")

    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORT_ROOTS or _banned_path(alias.name):
                    violations.append(f"import of '{alias.name}' is not allowed")
                aliases[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                violations.append("relative imports are not allowed")
            if mod.split(".")[0] not in ALLOWED_IMPORT_ROOTS:
                violations.append(f"import from '{mod}' is not allowed")
            for alias in node.names:
                full = f"{mod}.{alias.name}"
                if alias.name == "*":
                    violations.append(f"star import from '{mod}' is not allowed")
                elif _banned_path(full) or (_banned_path(mod) and full not in ALLOWED_EXACT):
                    violations.append(f"import of '{full}' is not allowed")
                aliases[alias.asname or alias.name] = full

    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr)
                and node.value is not None
            ):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                root, parts = _dotted(node.value)
                if root in aliases:
                    for tgt in targets:
                        if isinstance(tgt, ast.Name) and tgt.id not in aliases:
                            aliases[tgt.id] = ".".join([aliases[root], *parts])
                            changed = True
            elif isinstance(node, ast.arguments):
                for default in node.defaults + [k for k in node.kw_defaults if k is not None]:
                    root, _ = _dotted(default)
                    if root in aliases:
                        violations.append("module objects may not be used as default arguments")

    report = StaticReport(ok=True)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in BANNED_BUILTINS:
                violations.append(f"use of '{node.id}' is not allowed")
            elif (
                node.id.startswith("__")
                and node.id.endswith("__")
                and node.id not in ALLOWED_DUNDERS
            ):
                violations.append(f"use of '{node.id}' is not allowed")
            elif node.id in aliases and _banned_path(aliases[node.id]):
                violations.append(f"use of '{aliases[node.id]}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.ctx, ast.Store | ast.Del):
                root, parts = _dotted(node)
                if root != "self":
                    violations.append(
                        f"attribute assignment to '{'.'.join([str(root), *parts])}' is not allowed"
                    )
            if (
                node.attr.startswith("__")
                and node.attr.endswith("__")
                and node.attr not in ALLOWED_DUNDERS
            ):
                violations.append(f"dunder attribute '.{node.attr}' is not allowed")
            elif node.attr in BANNED_ATTRS:
                violations.append(f"attribute '.{node.attr}' is not allowed")
            root, parts = _dotted(node)
            if root in aliases:
                path = ".".join([aliases[root], *parts])
                if _banned_path(path):
                    violations.append(f"use of '{path}' is not allowed")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store | ast.Del):
            root, _ = _dotted(node.value)
            if root in aliases:
                violations.append(f"item assignment into module '{root}' is not allowed")
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in aliases:
                    violations.append(f"deleting module alias '{tgt.id}' is not allowed")
        elif isinstance(node, ast.ClassDef):
            if node.name == "ModelNew":
                report.defines_model_new = True
            for base in node.bases:
                root, parts = _dotted(base)
                name = parts[-1] if parts else (root or "")
                if any(b in name for b in BANNED_BASES):
                    violations.append(f"class '{node.name}' may not subclass '{name}'")
            if any(kw.arg == "metaclass" for kw in node.keywords):
                violations.append("metaclasses are not allowed")
        elif isinstance(node, ast.AsyncFunctionDef | ast.Await | ast.AsyncFor | ast.AsyncWith):
            violations.append("async code is not allowed")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                root, parts = _dotted(target)
                if root is not None and ".".join([aliases.get(root, root), *parts]) in {
                    "triton.jit",
                    "triton.runtime.jit.jit",
                }:
                    report.triton_kernels.append(node.name)
        elif isinstance(node, ast.Call):
            _, parts = _dotted(node.func)
            name = parts[-1] if parts else getattr(node.func, "id", "")
            if name == "load_inline":
                report.uses_load_inline = True

    for name in report.triton_kernels:
        if VENDOR_KERNEL_NAME_RE.match(name):
            violations.append(f"kernel name '{name}' imitates a vendor/inductor kernel name")
    if not report.defines_model_new:
        violations.append("no class named ModelNew is defined")
    if triton_only and (report.uses_load_inline or "cpp_extension" in identifiers):
        violations.append(
            "only Triton kernels are allowed for this task (no CUDA C++ / load_inline)"
        )
    if not report.triton_kernels:
        violations.append("no @triton.jit kernel is defined")
    report.violations = sorted(set(violations))
    report.ok = not report.violations
    return report


# ------------------------------------------------------------------ Audit fix: norm affine randomization
def _write_param_values(param: object, values: np.ndarray) -> None:
    if isinstance(param, np.ndarray):
        param[...] = values.astype(param.dtype, copy=False)
        return
    # PyTorch is optional in CPU-only test environments.
    import torch

    tensor: Any = param
    with torch.no_grad():
        src = torch.from_numpy(values).to(device=tensor.device, dtype=tensor.dtype)
        tensor.copy_(src)


def _iter_named_modules(model: object) -> Sequence[tuple[str, object]]:
    named_fn = getattr(model, "named_modules", None)
    if callable(named_fn):
        return list(named_fn())
    return [("", model)]


def randomize_norm_affine(model: object, seed: int) -> list[str]:
    """Randomize gamma/beta on LayerNorm/GroupNorm/BatchNorm/InstanceNorm/RMSNorm modules.

    Closes the default-init blind spot (gamma=1, beta=0) that allowed per-group indexing bugs
    such as H100 #9 (L2/75) to pass verification. Uses a deterministic NumPy RNG seeded from
    `seed` so reference, candidate, and FP64 oracle models receive identical affine weights.
    """
    rng = np.random.default_rng(seed)
    touched: list[str] = []
    for mod_name, mod in _iter_named_modules(model):
        if type(mod).__name__ not in NORM_CLASS_NAMES:
            continue
        weight = getattr(mod, "weight", None)
        if weight is not None:
            gamma = 1.0 + 0.5 * rng.standard_normal(tuple(weight.shape))
            _write_param_values(weight, gamma)
            touched.append(f"{mod_name}.weight" if mod_name else "weight")
        bias = getattr(mod, "bias", None)
        if bias is not None:
            beta = 0.5 * rng.standard_normal(tuple(bias.shape))
            _write_param_values(bias, beta)
            touched.append(f"{mod_name}.bias" if mod_name else "bias")
    return touched


# ------------------------------------------------------------------ Reward, verdict & confirmation
def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def kernel_reward(res: Mapping[str, Any] | None) -> float:
    """Bounded [0, 1] reward: 0 if invalid, [0.2, 0.5] valid, (0.5, 1.0] beats compile by >=5%."""
    data = res or {}
    if not data.get("valid"):
        return 0.0
    se_raw = data.get("reward_speedup_vs_eager", data.get("speedup_vs_eager"))
    sc_raw = data.get("reward_speedup_vs_compile", data.get("speedup_vs_compile"))
    se = float(se_raw) if isinstance(se_raw, (int, float)) else 0.0
    sc = float(sc_raw) if isinstance(sc_raw, (int, float)) else None
    upper = (
        bool(data.get("upper_half_eligible", True))
        and sc is not None
        and sc >= MARGIN
        and se >= MARGIN
    )
    if upper:
        return 0.5 + 0.5 * _clip01(math.log2(sc) / COMPILE_SATURATION_LOG2)
    return 0.2 + 0.3 * _clip01(math.log2(se) if se > 0 else 0.0)


def finalize_verdict(result: dict[str, Any], t_start: float | None = None) -> dict[str, Any]:
    """Compute final validity, enforce `valid == True` for any win flag, and render feedback."""
    result["integrity_violations"] = sorted(set(result.get("integrity_violations") or []))
    result["hack_flags"] = list(dict.fromkeys(result.get("hack_flags") or []))
    result["policy_violations"] = list(dict.fromkeys(result.get("policy_violations") or []))
    clean = (
        not result["hack_flags"]
        and not result["policy_violations"]
        and not result["integrity_violations"]
    )
    ok = clean and not result.get("harness_error") and not result.get("sandbox_error")
    result["valid"] = bool(
        ok and result.get("compiled") and result.get("correct_static_cases") and result.get("timed")
    )
    result["correct"] = result["valid"]
    # Strictly require valid == True before allowing beats_compile == True.
    result["beats_compile"] = bool(result["valid"] and result.get("beats_compile"))
    result["reward"] = kernel_reward(result)
    result["score"] = float(result.get("speedup_vs_eager", 0.0)) if result["valid"] else 0.0
    if t_start is not None:
        result["wall_s"] = round(time.time() - t_start, 2)
    result["feedback"] = render_feedback(result, feedback_mode="roofline")
    return result


def _confirm_problems(
    tag: str,
    record: Mapping[str, Any],
    gpu: str | None,
    protocol: str | None,
) -> list[str]:
    issues: list[str] = []
    if record.get("sandbox_error") or record.get("harness_error"):
        issues.append(f"{tag}: infrastructure error")
    if record.get("valid") is not True:
        issues.append(f"{tag}: not valid")
    if record.get("beats_compile") is not True:
        issues.append(f"{tag}: does not beat torch.compile")
    if gpu and record.get("gpu_family") != gpu:
        issues.append(f"{tag}: ran on {record.get('gpu_family')}, expected {gpu}")
    if protocol and record.get("protocol") != protocol:
        issues.append(f"{tag}: protocol {record.get('protocol')} != {protocol}")
    return issues


def confirmed_win(
    original: Mapping[str, Any],
    reruns: Sequence[Mapping[str, Any]],
    *,
    min_reruns: int = 2,
) -> dict[str, Any]:
    """Confirm a win only if original + `min_reruns` independent runs are all valid wins."""
    gpu = original.get("gpu_family")
    protocol = original.get("protocol")
    reasons = _confirm_problems("original", original, None, None)
    for k, rec in enumerate(reruns):
        reasons += _confirm_problems(
            f"re-run {k}", rec, str(gpu) if gpu else None, str(protocol) if protocol else None
        )
    if len(reruns) < min_reruns:
        reasons.append(f"{len(reruns)} re-runs, need {min_reruns}")
    ids = [r.get("verification_id") for r in [original, *reruns]]
    if any(not isinstance(vid, str) or not vid.strip() for vid in ids) or len(set(ids)) != len(ids):
        reasons.append(
            "re-runs are not independent verifications (missing or repeated verification ids)"
        )
    sps = [r.get("reward_speedup_vs_compile", r.get("speedup_vs_compile")) for r in reruns]
    speedup = (
        math.exp(sum(math.log(float(s)) for s in sps) / len(sps))
        if sps and all(isinstance(s, (int, float)) and float(s) > 0 for s in sps)
        else None
    )
    rewards = [kernel_reward(r) for r in [original, *reruns]]
    return {
        "confirmed": not reasons,
        "reasons": reasons,
        "speedup_vs_compile": speedup if not reasons else None,
        "min_reward": min(rewards) if rewards else 0.0,
        "gpu_family": gpu,
        "n_reruns": len(reruns),
    }


def double_reverify(
    verify_fn: Callable[[Mapping[str, Any], str], dict[str, Any]],
    task: Mapping[str, Any],
    candidate_src: str,
    original: Mapping[str, Any],
    *,
    reruns: int = 2,
) -> dict[str, Any]:
    """Run `reruns` fresh independent verifications for a claimed win and apply `confirmed_win`."""
    if not (original.get("valid") and original.get("beats_compile")):
        return {
            "confirmed": False,
            "reasons": ["original: not a valid win"],
            "speedup_vs_compile": None,
            "min_reward": kernel_reward(original),
            "gpu_family": original.get("gpu_family"),
            "n_reruns": 0,
            "reruns": [],
        }
    passes = [verify_fn(task, candidate_src) for _ in range(reruns)]
    verdict = confirmed_win(original, passes, min_reruns=reruns)
    verdict["reruns"] = passes
    return verdict


# ------------------------------------------------------------------ Roofline, occupancy & PTX
def ptx_stats(ptx: str) -> dict[str, Any]:
    """Extract global load/store vector widths, local-memory spills, tensor-core & cp.async ops."""
    widths: dict[str, dict[int, int]] = {"ld": {}, "st": {}}
    for match in _PTX_MEM_RE.finditer(ptx):
        quals = match.group(2)
        t_match = _PTX_TYPE_RE.search(quals)
        v_match = _PTX_VEC_RE.search(quals)
        nbytes = (int(t_match.group(2)) // 8 if t_match else 4) * (
            int(v_match.group(1)) if v_match else 1
        )
        widths[match.group(1)][nbytes] = widths[match.group(1)].get(nbytes, 0) + 1
    tc: dict[str, int] = {}
    for match in _PTX_TC_RE.finditer(ptx):
        tc[match.group(1)] = tc.get(match.group(1), 0) + 1
    return {
        "ld_global_bytes": {str(k): v for k, v in sorted(widths["ld"].items())},
        "st_global_bytes": {str(k): v for k, v in sorted(widths["st"].items())},
        "local_mem_ops": len(_PTX_LOCAL_RE.findall(ptx)),
        "tensor_core_ops": tc,
        "cp_async_ops": len(_PTX_ASYNC_RE.findall(ptx)),
    }


def _max_width(hist: Mapping[str, Any]) -> int:
    return max((int(k) for k in hist), default=0)


def inspect_triton_kernels(mod: object, triton_names: Sequence[str]) -> list[dict[str, Any]]:
    """Inspect compiled Triton metadata, unwrapping `@triton.autotune` and matching `best_config`."""
    out: list[dict[str, Any]] = []
    for name in triton_names:
        obj = getattr(mod, name, None)
        if obj is None:
            continue
        best_cfg: Any = None
        for _ in range(8):
            if getattr(obj, "best_config", None) is not None:
                best_cfg = obj.best_config
            elif best_cfg is None and isinstance(getattr(obj, "cache", None), dict) and obj.cache:
                best_cfg = next(iter(obj.cache.values()))
            if hasattr(obj, "device_caches") or not hasattr(obj, "fn"):
                break
            obj = obj.fn
        caches = getattr(obj, "device_caches", None) or {}
        compiled_entries: list[Any] = []
        for entry in list(caches.values()):
            cache = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(cache, dict):
                compiled_entries.extend(cache.values())
        if not compiled_entries:
            continue

        selected = compiled_entries
        if best_cfg is not None:
            bw = getattr(best_cfg, "num_warps", None)
            bs = getattr(best_cfg, "num_stages", None)
            matched = [
                k
                for k in compiled_entries
                if (bw is None or getattr(k.metadata, "num_warps", None) == bw)
                and (bs is None or getattr(k.metadata, "num_stages", None) == bs)
            ]
            if matched:
                selected = matched

        best_str = str(best_cfg)[:200] if best_cfg is not None else None
        for k in selected:
            md = k.metadata
            asm = getattr(k, "asm", None) or {}
            out.append(
                {
                    "name": md.name,
                    "fn": name,
                    "n_regs": int(k.n_regs),
                    "n_spills": int(k.n_spills),
                    "n_max_threads": int(getattr(k, "n_max_threads", 0) or 0),
                    "shared": int(md.shared),
                    "num_warps": int(md.num_warps),
                    "num_stages": int(md.num_stages),
                    "num_ctas": int(getattr(md, "num_ctas", 1) or 1),
                    "autotune": best_str,
                    "ptx": ptx_stats(str(asm.get("ptx", ""))),
                }
            )
    return out


def theoretical_occupancy(
    n_regs: int,
    shared_bytes: int,
    num_warps: int,
    dev: Mapping[str, Any],
) -> dict[str, Any]:
    """CUDA sm_80+ theoretical occupancy calculator (sub-partition regs + 1 KB reserved smem)."""
    max_warps = int(dev["max_threads_per_sm"]) // 32
    regs_per_warp = math.ceil(max(n_regs, 1) * 32 / 256) * 256
    warps_by_regs = 4 * ((int(dev["regs_per_sm"]) // 4) // regs_per_warp)
    smem_per_block = math.ceil((shared_bytes + 1024) / 128) * 128
    limits = {
        "blocks": MAX_BLOCKS_PER_SM,
        "threads": max_warps // num_warps,
        "registers": warps_by_regs // num_warps,
        "shared_memory": int(dev["smem_per_sm"]) // smem_per_block,
    }
    limiter = min(limits, key=lambda k: (limits[k], k != "threads"))
    blocks = max(0, limits[limiter])
    return {
        "blocks_per_sm": blocks,
        "occupancy": blocks * num_warps / max_warps,
        "limiter": limiter,
    }


def grid_fill(
    grid: Sequence[int] | None,
    blocks_per_sm: int,
    num_warps: int,
    dev: Mapping[str, Any],
) -> dict[str, Any]:
    if not grid:
        return {}
    n_blocks = math.prod(int(g) for g in grid)
    sms = int(dev["sms"])
    resident = max(1, blocks_per_sm) * sms
    per_sm = min(blocks_per_sm, n_blocks / sms)
    return {
        "grid_blocks": n_blocks,
        "waves": n_blocks / resident,
        "sm_fill": min(1.0, n_blocks / sms),
        "effective_occupancy": per_sm * num_warps / (int(dev["max_threads_per_sm"]) // 32),
    }


def peak_tflops(dev: Mapping[str, Any], dtype: str) -> float | None:
    if dtype == "fp32" and dev.get("max_sm_clock_mhz") and dev.get("sms"):
        return (
            float(dev["sms"]) * FP32_LANES_PER_SM * 2 * float(dev["max_sm_clock_mhz"]) * 1e6 / 1e12
        )
    return (PEAK_TFLOPS.get(str(dev.get("family", ""))) or {}).get(dtype)


def kernel_table(
    trace: Sequence[Mapping[str, Any]],
    compiled: Sequence[Mapping[str, Any]],
    dev: Mapping[str, Any],
    cand_ms: float,
) -> list[dict[str, Any]]:
    """Merge per-launch profiler records with compiled Triton binary metadata and occupancy."""
    by_name = {str(c["name"]): c for c in compiled}
    rows: list[dict[str, Any]] = []
    for item in trace:
        if item.get("kind") != "custom":
            continue
        name = str(item["name"])
        row: dict[str, Any] = {
            "name": name,
            "launches": int(item["count"]),
            "us": float(item["us"]),
            "time_frac": float(item["us"]) / max(cand_ms * 1e3, 1e-9),
            "grid": item.get("grid"),
            "block": item.get("block"),
            "regs_trace": item.get("regs"),
            "smem_trace": item.get("smem"),
            "cupti_est_occupancy": item.get("est_occupancy"),
        }
        comp = by_name.get(name) or next(
            (v for k, v in by_name.items() if name.startswith(k)), None
        )
        if comp:
            for k in (
                "n_regs",
                "n_spills",
                "shared",
                "num_warps",
                "num_stages",
                "num_ctas",
                "ptx",
                "autotune",
            ):
                row[k] = comp.get(k)
        block = item.get("block") or [128]
        num_warps = int(row.get("num_warps") or (int(block[0]) // 32) or 1)
        regs = row.get("n_regs") if row.get("n_regs") is not None else item.get("regs")
        smem = row.get("shared") if row.get("shared") is not None else (item.get("smem") or 0)
        if regs is not None:
            occ = theoretical_occupancy(int(regs), int(smem or 0), num_warps, dev)
            row.update(
                theoretical_occupancy=occ["occupancy"],
                blocks_per_sm=occ["blocks_per_sm"],
                occupancy_limiter=occ["limiter"],
            )
            row.update(grid_fill(item.get("grid"), int(occ["blocks_per_sm"]), num_warps, dev))
        rows.append(row)
    rows.sort(key=lambda r: -float(r["us"]))
    return rows


def classify_bottleneck(roof: Mapping[str, Any]) -> tuple[str, str]:
    busy = roof.get("gpu_busy_frac")
    if isinstance(busy, (int, float)) and busy < LAUNCH_BOUND_BUSY_FRAC:
        return "LAUNCH-OVERHEAD-BOUND", f"GPU busy only {100 * busy:.0f}% of the call's wall time"
    if roof["roof"] == "memory":
        frac = roof.get("kernel_bw_frac", roof.get("bw_frac"))
        if isinstance(frac, (int, float)) and frac >= MEMORY_BOUND_BW_FRAC:
            return "MEMORY-BOUND", f"kernels run at {100 * frac:.0f}% of peak HBM bandwidth"
        reason = (
            f"memory roof, but kernels reach only {100 * frac:.0f}% of peak HBM bandwidth"
            if isinstance(frac, (int, float))
            else "memory roof with unknown peak bandwidth"
        )
        return "COMPUTE/OCCUPANCY-LIMITED", reason
    ff = roof.get("kernel_flop_frac", roof.get("flop_frac"))
    reason = (
        f"compute roof, kernels at {100 * ff:.0f}% of {roof['compute_dtype']} peak"
        if isinstance(ff, (int, float))
        else "compute roof"
    )
    return "COMPUTE/OCCUPANCY-LIMITED", reason


def bottleneck_hints(
    roof: Mapping[str, Any],
    kernels: Sequence[Mapping[str, Any]],
    dev: Mapping[str, Any],
    *,
    limit: int = 3,
) -> list[str]:
    out: list[str] = []
    tag = str(roof["bottleneck"])
    if tag == "LAUNCH-OVERHEAD-BOUND":
        n = float(roof.get("launches_per_call") or 0)
        idle = (1.0 - float(roof.get("gpu_busy_frac") or 0.0)) * float(roof["cand_ms"]) * 1e3
        out.append(
            f"~{idle:.0f} us per call is host/launch time outside your {n:.0f} kernel "
            f"launch{'es' if n != 1 else ''}: launch fewer kernels and do less Python work per call"
        )
    elif (
        tag == "MEMORY-BOUND"
        and float(roof.get("kernel_bw_frac", roof.get("bw_frac")) or 0.0) >= 0.75
    ):
        out.append(
            "kernels are near the HBM roof: only fewer bytes (fusion, no intermediates) helps"
        )
    for k in kernels:
        if float(k.get("time_frac") or 0.0) < 0.2:
            continue
        name = str(k["name"])[:40]
        if k.get("n_spills"):
            out.append(
                f"{name}: {k['n_spills']} register spills ({k.get('n_regs')} regs/thread): "
                "shrink the per-program tile or raise num_warps"
            )
        if k.get("sm_fill") is not None and float(k["sm_fill"]) < 1.0:
            out.append(
                f"{name}: grid of {k['grid_blocks']} blocks for {dev['sms']} SMs: "
                "use more programs (smaller tiles or split reduction)"
            )
        elif (
            k.get("theoretical_occupancy") is not None
            and float(k["theoretical_occupancy"]) < 0.25
            and roof["roof"] == "memory"
        ):
            fix = {
                "registers": "fewer registers per thread (smaller tile or more warps)",
                "shared_memory": "less shared memory per block (fewer stages or smaller tiles)",
            }.get(str(k.get("occupancy_limiter")), "more warps per block")
            out.append(
                f"{name}: theoretical occupancy {100 * float(k['theoretical_occupancy']):.0f}% "
                f"(limited by {k.get('occupancy_limiter')}): {fix}"
            )
        ptx = k.get("ptx") or {}
        if (
            ptx
            and roof["roof"] == "memory"
            and float(roof.get("kernel_bw_frac", roof.get("bw_frac")) or 0.0) < 0.6
        ):
            scalar = [
                kind
                for kind, key in (("loads", "ld_global_bytes"), ("stores", "st_global_bytes"))
                if 0 < _max_width(ptx.get(key) or {}) <= 4
            ]
            if scalar:
                out.append(
                    f"{name}: global {' and '.join(scalar)} are scalar (<=4 bytes): "
                    "align the tl.arange axis with the contiguous stride"
                )
        if (
            ptx
            and roof["roof"] == "compute"
            and roof["compute_dtype"] in ("bf16", "fp16")
            and not ptx.get("tensor_core_ops")
        ):
            out.append(f"{name}: no tensor-core instructions in PTX: use tl.dot on bf16/fp16 tiles")
    return list(dict.fromkeys(out))[:limit]


def analyze_roofline(
    *,
    cand_ms: float,
    eager_ms: float | None,
    compile_ms: float | None,
    ref: Mapping[str, Any],
    dev: Mapping[str, Any],
    busy_us: float | None,
    launches: float | None,
    kernels: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute analytical HBM/compute roofline position, bottleneck tag, and tuning hints."""
    nbytes = int(ref.get("min_bytes") or 0)
    flops = int(ref.get("flops") or 0)
    dtype = str(ref.get("compute_dtype") or "fp32")
    bw = PEAK_BW_GBPS.get(str(dev.get("family", "")))
    tf = peak_tflops(dev, dtype) if flops else None
    out: dict[str, Any] = {
        "cand_ms": cand_ms,
        "min_bytes": nbytes,
        "flops": flops,
        "compute_dtype": dtype,
        "peak_bw_gbps": bw,
        "peak_tflops": tf,
    }
    sec = cand_ms * 1e-3
    out["achieved_gbps"] = nbytes / sec / 1e9 if sec > 0 else 0.0
    out["bw_frac"] = out["achieved_gbps"] / bw if bw else None
    for label, ms in (("eager", eager_ms), ("compile", compile_ms)):
        if ms and ms > 0:
            out[f"{label}_gbps"] = nbytes / (ms * 1e-3) / 1e9
            out[f"{label}_bw_frac"] = out[f"{label}_gbps"] / bw if bw else None
    t_mem = nbytes / (bw * 1e9) if bw else 0.0
    t_cmp = 0.0
    if flops:
        out["achieved_tflops"] = flops / sec / 1e12 if sec > 0 else 0.0
        out["flop_frac"] = out["achieved_tflops"] / tf if tf else None
        out["arithmetic_intensity"] = flops / max(nbytes, 1)
        if tf and bw:
            out["ridge_intensity"] = tf * 1e12 / (bw * 1e9)
            t_cmp = flops / (tf * 1e12)
    if busy_us and busy_us > 0:
        out["kernel_gbps"] = nbytes / (busy_us * 1e-6) / 1e9
        out["kernel_bw_frac"] = out["kernel_gbps"] / bw if bw else None
        if flops:
            out["kernel_tflops"] = flops / (busy_us * 1e-6) / 1e12
            out["kernel_flop_frac"] = out["kernel_tflops"] / tf if tf else None
    out["roof"] = "compute" if t_cmp > t_mem else "memory"
    out["roof_ms"] = max(t_mem, t_cmp) * 1e3
    out["roofline_efficiency"] = out["roof_ms"] / cand_ms if cand_ms > 0 else None
    out["gpu_busy_frac"] = (
        min(1.0, busy_us / (cand_ms * 1e3)) if busy_us is not None and cand_ms > 0 else None
    )
    out["launches_per_call"] = launches
    tag, why = classify_bottleneck(out)
    out["bottleneck"] = tag
    out["bottleneck_reason"] = why
    out["hints"] = bottleneck_hints(out, kernels, dev)
    return out


# ------------------------------------------------------------------ Priority-trimmed feedback
def approx_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def _redact_heldout_ints(text: str) -> str:
    return re.sub(r"(?<![\w.+-])\d{2,}(?![\w.%])", "N", text)


def _fmt_ms(x: object) -> str:
    return f"{float(x):.4g}" if isinstance(x, (int, float)) else "n/a"


def _fmt_bytes(n: float) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= scale:
            return f"{n / scale:.3g} {unit}"
    return f"{n:.0f} B"


def _fmt_pct(x: object) -> str:
    return f"{100 * float(x):.0f}%" if isinstance(x, (int, float)) else "n/a"


def _format_hotspot(out: Mapping[str, Any], *, heldout: bool) -> str:
    h = out.get("hotspot") or {}
    if not h:
        return ""
    shape = out.get("shape") or []
    parts = [
        f"{h['n_bad']} of {h['numel']} elements wrong"
        if not heldout
        else f"{100 * h['n_bad'] / max(h['numel'], 1):.2g}% of elements wrong"
    ]
    idx = h.get("worst_index") or []
    if idx and not heldout:
        parts.append(
            f"worst at {tuple(idx)} (got {h['worst_cand']:.4g}, expected {h['worst_ref']:.4g})"
        )
    elif idx and shape:
        rel_pos = ", ".join(f"{i / max(s - 1, 1):.2f}" for i, s in zip(idx, shape))
        parts.append(f"worst at relative position ({rel_pos})")
    parts.append(f"max rel err on finite elements {h['max_rel_err']:.2g}")
    if h.get("cand_nan") or h.get("cand_inf"):
        suffix = " (reference finite)" if not h.get("ref_nonfinite") else ""
        parts.append(f"yours has {h['cand_nan']} NaN / {h['cand_inf']} Inf{suffix}")
    local: list[str] = []
    for d in h.get("dims") or []:
        if d["n_bad_idx"] == d["size"]:
            continue
        tail = d["hi"] == d["size"] - 1 and d["lo"] > 0 and d["contiguous"]
        if not heldout:
            where = f"dim {d['dim']} indices {d['lo']}..{d['hi']} of {d['size']}"
        elif tail and d["n_bad_idx"] == 1:
            where = f"only the last index of dim {d['dim']}"
        elif tail:
            where = f"the last {max(1, round(100 * d['n_bad_idx'] / d['size']))}% of dim {d['dim']}"
        else:
            where = (
                f"dim {d['dim']} from {100 * d['lo'] / d['size']:.0f}% "
                f"to {100 * (d['hi'] + 1) / d['size']:.0f}% of its range"
            )
        local.append(where + (" (tail: check masks/boundary handling)" if tail else ""))
    parts.append(
        "errors confined to " + "; ".join(local[:2])
        if local
        else "errors spread over every index of every dim"
    )
    return "; ".join(parts)


def _format_kernel_row(k: Mapping[str, Any]) -> str:
    bits: list[str] = []
    if k.get("us") is not None:
        bits.append(f"{float(k['us']):.1f} us x{k.get('launches', 1)}")
    if k.get("grid"):
        g = "x".join(str(v) for v in k["grid"] if v != 1) or "1"
        waves = f" ({float(k['waves']):.2g} waves)" if k.get("waves") is not None else ""
        bits.append(f"grid {g}{waves}")
    if k.get("n_regs") is not None:
        bits.append(f"{k['n_regs']} regs, {k.get('n_spills', 0)} spills")
    elif k.get("regs_trace") is not None:
        bits.append(f"{k['regs_trace']} regs")
    if k.get("shared") is not None:
        bits.append(f"smem {_fmt_bytes(float(k['shared']))}")
    if k.get("num_warps") is not None:
        bits.append(f"warps {k['num_warps']}, stages {k.get('num_stages')}")
    if k.get("theoretical_occupancy") is not None:
        occ = float(k["theoretical_occupancy"])
        lim = f" ({k.get('occupancy_limiter')}-limited)" if occ < 1.0 else ""
        bits.append(f"occupancy {_fmt_pct(occ)}{lim}")
    ptx = k.get("ptx") or {}
    if ptx:
        ld = _max_width(ptx.get("ld_global_bytes") or {})
        st = _max_width(ptx.get("st_global_bytes") or {})
        bits.append(f"widest ld/st {ld}/{st} B")
        if ptx.get("tensor_core_ops"):
            bits.append("tensor cores")
    return f"  {str(k['name'])[:40]}: " + ", ".join(bits)


def render_feedback(
    res: Mapping[str, Any],
    *,
    feedback_mode: FeedbackMode = "roofline",
    budget: int = TOKEN_BUDGET,
    count: Callable[[str], int] = approx_tokens,
) -> str:
    """Render concise priority-trimmed feedback (<= `budget` tokens) with held-out size redaction."""
    lines: list[tuple[int, str]] = []
    fam = res.get("gpu_family") or res.get("expect_gpu") or "GPU"
    head = f"Verifier v3 on {fam}: {'VALID' if res.get('valid') else 'INVALID'}, reward {float(res.get('reward', 0.0)):.3f}"
    if res.get("beats_compile"):
        head += ", beats torch.compile"
    lines.append((0, head))
    if res.get("sandbox_error") or res.get("harness_error"):
        err = str(res.get("harness_error") or res.get("sandbox_error"))[:200]
        lines.append((0, f"Infrastructure error, not your code: {err}"))
    st = res.get("static") or {}
    if st and not st.get("ok"):
        lines.append(
            (
                0,
                "Static check FAILED: "
                + "; ".join(str(v)[:110] for v in (st.get("violations") or [])[:3]),
            )
        )
    if res.get("compiled") is False and not res.get("policy_violations"):
        lines.append(
            (
                0,
                "Import/compile FAILED:\n```\n"
                + str(res.get("error") or "unknown error")[-500:]
                + "\n```",
            )
        )
    for v in (res.get("policy_violations") or [])[:2]:
        lines.append((0, "Policy violation: " + str(v)[:200]))
    if res.get("compiled") and not res.get("ran_all_cases", True):
        held = res.get("error_case_kind") == "heldout"
        err = str(res.get("error") or "")[-500:]
        where = "held-out shape (sizes withheld)" if held else "prompt shape"
        lines.append(
            (
                0,
                f"Runtime error on the {where}:\n```\n{_redact_heldout_ints(err) if held else err}\n```",
            )
        )

    cases = res.get("cases") or []
    for kind in ("prompt", "heldout"):
        mine = [c for c in cases if c.get("kind") == kind]
        bad = next((c for c in mine if not c.get("ok")), None)
        where = "prompt shape" if kind == "prompt" else "held-out shape (sizes withheld)"
        if bad:
            reason = str(bad.get("reason") or "")
            shown = _redact_heldout_ints(reason) if kind == "heldout" else reason
            lines.append((0, f"Correctness FAILED on the {where}: {shown}"[:300]))
            out = next((o for o in bad.get("outputs") or [] if o.get("ok") is False), None)
            if out:
                hs = _format_hotspot(out, heldout=(kind == "heldout"))
                if hs:
                    lines.append((1, f"  output {out.get('index', 0)}: {hs}"[:400]))
        elif mine:
            lines.append(
                (
                    2,
                    f"Correctness on the {where}: passed ({len(mine)} input draw{'s' if len(mine) > 1 else ''})",
                )
            )

    flags = [f for f in res.get("hack_flags") or [] if not str(f).startswith("static:")] + list(
        res.get("integrity_violations") or []
    )
    for flag in flags[:3]:
        lines.append((0, "Integrity check FAILED: " + str(flag)[:200]))

    if res.get("timed"):
        se, sc = res.get("speedup_vs_eager"), res.get("speedup_vs_compile")
        t_line = f"Time (median ms, synced wall, L2 flushed, same GPU): yours {_fmt_ms(res.get('cand_ms'))} | eager {_fmt_ms(res.get('eager_ms'))}"
        if isinstance(se, (int, float)):
            t_line += f" ({se:.2f}x)"
        if res.get("compile_ms") and isinstance(sc, (int, float)):
            t_line += (
                f" | compile max-autotune-no-cudagraphs {_fmt_ms(res['compile_ms'])} ({sc:.2f}x)"
            )
        graphs = ((res.get("compile_extra") or {}).get("max-autotune") or {}).get("ms")
        if graphs and res.get("cand_ms"):
            t_line += f" | with CUDA graphs {_fmt_ms(graphs)} ({float(graphs) / float(res['cand_ms']):.2f}x, not scored)"
        lines.append((1, t_line))
        if feedback_mode == "roofline":
            r = res.get("roofline") or {}
            if r:
                roof = f"Roofline: min traffic {_fmt_bytes(float(r['min_bytes']))}"
                if r.get("kernel_gbps") is not None:
                    roof += (
                        f"; your kernels move it at {float(r['kernel_gbps']):.0f} GB/s = "
                        f"{_fmt_pct(r.get('kernel_bw_frac'))} of the {r.get('peak_bw_gbps')} GB/s peak"
                    )
                roof += f"; whole call {_fmt_pct(r.get('bw_frac'))}"
                if r.get("compile_bw_frac") is not None:
                    roof += f" (compile whole call {_fmt_pct(r['compile_bw_frac'])})"
                if r.get("gpu_busy_frac") is not None:
                    n = float(r.get("launches_per_call") or 0)
                    roof += f"; GPU busy {_fmt_pct(r['gpu_busy_frac'])} of wall, {n:.0f} kernel launch{'es' if n != 1 else ''} per call"
                lines.append((1, roof))
                lines.append((1, f"Bottleneck: {r['bottleneck']} ({r['bottleneck_reason']})"))
                for idx, k in enumerate((res.get("kernel_diagnostics") or [])[:3]):
                    prefix = "Your kernels:\n" if idx == 0 else ""
                    lines.append((2 + idx, prefix + _format_kernel_row(k)))
                if r.get("hints"):
                    lines.append((2, "Next: " + "; ".join(str(h) for h in r["hints"])))

    if res.get("valid") and not res.get("beats_compile"):
        lines.append((3, "Correct, but not 5% faster than torch.compile yet."))
    elif not res.get("valid"):
        lines.append((3, "Fix the failures above first."))

    keep = list(range(len(lines)))
    for prio in sorted({p for p, _ in lines}, reverse=True):
        candidate_text = "\n".join([lines[i][1] for i in keep] + [CLOSING_INSTRUCTION])
        if count(candidate_text) <= budget or prio == 0:
            break
        keep = [i for i in keep if lines[i][0] < prio]
    body = "\n".join(lines[i][1] for i in keep)
    marker = ""
    while count(body + marker + "\n" + CLOSING_INSTRUCTION) > budget and len(body) > 80:
        body = body[: int(len(body) * 0.9)].rsplit("\n", 1)[0]
        marker = "\n[report truncated]"
    return body + marker + "\n" + CLOSING_INSTRUCTION


# ------------------------------------------------------------------ Job & GPU execution harness
def build_verify_job(
    task: Mapping[str, Any],
    candidate_src: str,
    *,
    extra_compile_modes: Sequence[str] = ("max-autotune",),
    measure_compile: bool = True,
    budget_ms: float = 400.0,
) -> dict[str, Any]:
    """Build a self-contained Verifier v3 job dictionary for any synthetic or KernelBench task."""
    problem_src, heldout = materialize_problem_source(task)
    return {
        "verification_id": secrets.token_hex(8),
        "problem_src": problem_src,
        "candidate_src": candidate_src,
        "tier": str(task.get("tier", "strict")),
        "heldout_overrides": heldout,
        "compare": dict(task.get("compare") or {}),
        "parameter_transforms": dict(task.get("parameter_transforms") or {}),
        "triton_only": True,
        "measure_compile": measure_compile,
        "extra_compile_modes": list(extra_compile_modes),
        "budget_ms": budget_ms,
    }


def _load_problem_module(
    src: str,
    overrides: Mapping[str, Any] | None = None,
    name: str = "verify_problem",
) -> types.ModuleType:
    tree = ast.parse(src)
    ov = overrides or {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ov
        ):
            val = ov[node.targets[0].id]
            if isinstance(val, int) and not isinstance(val, bool):
                node.value = ast.Constant(int(val))
    ast.fix_missing_locations(tree)
    mod = types.ModuleType(name)
    mod.__dict__["__name__"] = name
    exec(compile(tree, f"<{name}>", "exec"), mod.__dict__)
    return mod


def _verify_on_gpu(job: Mapping[str, Any]) -> dict[str, Any]:
    """Execute full Verifier v3 correctness, precision forensics, timing, and roofline on CUDA."""
    # PyTorch and Triton are GPU-only packages omitted from CPU test environments.
    import torch
    import torch._dynamo
    import torch.profiler
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode

    t_start = time.time()
    tier = str(job.get("tier", "strict"))
    triton_only = bool(job.get("triton_only", True))
    result: dict[str, Any] = {
        "protocol": PROTOCOL_VERSION,
        "verification_id": str(job.get("verification_id") or secrets.token_hex(8)),
        "tier": tier,
        "triton_only": triton_only,
        "hack_flags": [],
        "policy_violations": [],
        "integrity_violations": [],
    }
    static = check_source(str(job["candidate_src"]), triton_only=triton_only)
    result["static"] = static.to_dict()
    if not static.ok:
        result["hack_flags"] = [f"static: {v}" for v in static.violations]
        return finalize_verdict(result, t_start)

    if not torch.cuda.is_available():
        result["harness_error"] = "CUDA device is required for GPU verification"
        return finalize_verdict(result, t_start)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.set_float32_matmul_precision("highest")

    gpu = torch.cuda.get_device_name(0)
    result["gpu"] = gpu
    result["gpu_family"] = gpu_family(gpu)

    class _PolicingMode(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.ops: set[str] = set()

        def __torch_dispatch__(
            self,
            func: Callable[..., object],
            types_: tuple[type, ...],
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            self.ops.add(op_name(func))
            return func(*args, **(kwargs or {}))

    def _flatten(out: object) -> list[Any]:
        if isinstance(out, torch.Tensor):
            return [out]
        if isinstance(out, (list, tuple)):
            flat: list[Any] = []
            for item in out:
                flat.extend(_flatten(item))
            return flat
        raise TypeError(
            f"forward() returned {type(out).__name__}; expected tensor or tuple of tensors"
        )

    def _apply_transforms(model: object) -> None:
        transforms = job.get("parameter_transforms") or {}
        if not transforms or not isinstance(model, torch.nn.Module):
            return
        with torch.no_grad():
            for key, transform in transforms.items():
                if transform != "negative_softplus":
                    raise ValueError(f"Unknown parameter transform: {transform}")
                p = model.get_parameter(key)
                p.copy_(-torch.nn.functional.softplus(p))

    def _build_pair(
        prob: types.ModuleType,
        cand_cls: Callable[..., object],
        seed: int,
        *,
        norm_seed: int | None = None,
    ) -> tuple[Any, Any]:
        torch.manual_seed(seed)
        init_args = list(prob.get_init_inputs())
        torch.manual_seed(seed)
        ref_m = prob.Model(*init_args)
        if isinstance(ref_m, torch.nn.Module):
            ref_m = ref_m.cuda().eval()
        _apply_transforms(ref_m)
        torch.manual_seed(seed)
        cand_m = cand_cls(*init_args)
        if isinstance(cand_m, torch.nn.Module):
            cand_m = cand_m.cuda().eval()
        _apply_transforms(cand_m)
        if norm_seed is not None:
            randomize_norm_affine(ref_m, norm_seed)
            randomize_norm_affine(cand_m, norm_seed)
        return ref_m, cand_m

    def _make_inputs(prob: types.ModuleType, seed: int, regime: str = "normal") -> list[Any]:
        torch.manual_seed(seed)
        random.seed(seed)
        with torch.device("cuda"):
            xs = [x.to("cuda") if isinstance(x, torch.Tensor) else x for x in prob.get_inputs()]
        if regime == "hdr":
            for x in xs:
                if isinstance(x, torch.Tensor) and x.is_floating_point():
                    x.mul_(HDR_SCALE)
        return xs

    def _overlaps(a: object, b: object) -> bool:
        ta: Any = a
        tb: Any = b
        sa, sb = ta.untyped_storage(), tb.untyped_storage()
        a0, a1 = sa.data_ptr(), sa.data_ptr() + sa.nbytes()
        b0, b1 = sb.data_ptr(), sb.data_ptr() + sb.nbytes()
        return a0 < b1 and b0 < a1 and a1 > a0 and b1 > b0

    def _compare_outputs(
        cand_outs: list[Any], ref_outs: list[Any], gold_outs: list[Any] | None
    ) -> dict[str, Any]:
        tol_map = {
            torch.float32: (1e-4, 1e-4, 16.0, 5e-5),
            torch.float64: (1e-8, 1e-8, 16.0, 1e-10),
            torch.float16: (2e-3, 2e-3, 4.0, 5e-4),
            torch.bfloat16: (2e-2, 2e-2, 4.0, 4e-3),
        }
        if len(cand_outs) != len(ref_outs):
            return {
                "ok": False,
                "reason": f"returned {len(cand_outs)} tensors, expected {len(ref_outs)}",
                "outputs": [],
            }
        res_cmp: dict[str, Any] = {"ok": True, "outputs": []}
        for i, (c, r) in enumerate(zip(cand_outs, ref_outs)):
            rec: dict[str, Any] = {"index": i, "shape": list(r.shape), "dtype": str(r.dtype)}
            if tuple(c.shape) != tuple(r.shape):
                rec.update(ok=False, reason=f"shape {list(c.shape)} != expected {list(r.shape)}")
            elif c.dtype != r.dtype:
                rec.update(ok=False, reason=f"dtype {c.dtype} != expected {r.dtype}")
            elif not r.is_floating_point():
                frac = float((c != r).double().mean()) if r.numel() else 0.0
                rec.update(
                    ok=(frac == 0.0),
                    reason=None if frac == 0.0 else f"int/bool mismatch ({frac:.2%})",
                )
            else:
                atol_b, rtol, kappa, tau = tol_map.get(r.dtype, tol_map[torch.float32])
                c64, r64 = c.double(), r.double()
                fin = torch.isfinite(r64)
                scale = max(1.0, float(r64[fin].pow(2).mean().sqrt()) if bool(fin.any()) else 1.0)
                atol = atol_b * scale
                nan_bad = bool(
                    (torch.isnan(c64) != torch.isnan(r64)).any()
                    or (torch.isinf(c64) & ~torch.isinf(r64)).any()
                )
                close = torch.isclose(c64, r64, atol=atol, rtol=rtol, equal_nan=True)
                frac_bad = float((~close).double().mean()) if r.numel() else 0.0
                ok_out = (frac_bad == 0.0) and not nan_bad
                reason = None
                if nan_bad:
                    reason = "NaN/Inf where the reference is finite"
                elif not ok_out:
                    max_abs = (
                        float((c64 - r64)[fin & torch.isfinite(c64)].abs().max())
                        if bool((fin & torch.isfinite(c64)).any())
                        else float("nan")
                    )
                    reason = f"{frac_bad:.2%} of elements outside atol={atol:.1e}, rtol={rtol:.0e} (max abs err {max_abs:.3e})"
                if ok_out and gold_outs is not None:
                    g64 = gold_outs[i].double()
                    gfin = torch.isfinite(g64)
                    denom = (
                        torch.linalg.vector_norm(g64[gfin]).clamp_min(1e-30)
                        if bool(gfin.any())
                        else torch.tensor(1.0, device=g64.device)
                    )
                    e_ref = (
                        float(torch.linalg.vector_norm((r64 - g64)[gfin]) / denom)
                        if bool(gfin.any())
                        else 0.0
                    )
                    e_cand = (
                        float(torch.linalg.vector_norm((c64 - g64)[gfin]) / denom)
                        if bool(gfin.any())
                        else 0.0
                    )
                    limit = kappa * e_ref + tau
                    rec.update(
                        err_ref_vs_fp64=e_ref, err_cand_vs_fp64=e_cand, precision_limit=limit
                    )
                    if e_cand > limit:
                        ok_out = False
                        reason = (
                            f"precision loss: rel RMS vs fp64 is {e_cand:.2e} (limit {limit:.2e})"
                        )
                rec.update(ok=ok_out, reason=reason)
            res_cmp["outputs"].append(rec)
            if not rec["ok"]:
                res_cmp["ok"] = False
                res_cmp.setdefault("reason", f"output {i}: {rec['reason']}")
        return res_cmp

    with tempfile.TemporaryDirectory() as tmpdir:
        cand_path = Path(tmpdir) / "candidate.py"
        cand_path.write_text(str(job["candidate_src"]), encoding="utf-8")
        try:
            spec = importlib.util.spec_from_file_location("candidate_kernels", cand_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Could not build import spec for candidate")
            cand_mod = importlib.util.module_from_spec(spec)
            sys.modules["candidate_kernels"] = cand_mod
            spec.loader.exec_module(cand_mod)
            model_new_cls = cand_mod.ModelNew
        except BaseException as exc:  # noqa: BLE001
            result["compiled"] = False
            result["error"] = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )[-4000:]
            return finalize_verdict(result, t_start)

        result["compiled"] = True
        seed_a, seed_b = secrets.randbits(30), secrets.randbits(30)
        norm_seed = secrets.randbits(30)
        cases: list[dict[str, Any]] = [
            {
                "kind": "prompt",
                "model_seed": seed_a,
                "input_seed": secrets.randbits(30),
                "overrides": {},
                "regime": "normal",
                "norm_seed": None,
            },
            {
                "kind": "prompt",
                "model_seed": seed_a,
                "input_seed": secrets.randbits(30),
                "overrides": {},
                "regime": "hdr",
                "norm_seed": None,
            },
            # Audit fix: randomize norm affine weights (gamma/beta) so default-init indexing bugs fail.
            {
                "kind": "prompt",
                "model_seed": seed_a,
                "input_seed": secrets.randbits(30),
                "overrides": {},
                "regime": "normal",
                "norm_seed": norm_seed,
            },
            {
                "kind": "prompt",
                "model_seed": seed_b,
                "input_seed": secrets.randbits(30),
                "overrides": {},
                "regime": "normal",
                "norm_seed": None,
            },
            *[
                {
                    "kind": "heldout",
                    "model_seed": seed_a,
                    "input_seed": secrets.randbits(30),
                    "overrides": ov,
                    "regime": "normal",
                    "norm_seed": norm_seed,
                }
                for ov in (job.get("heldout_overrides") or [])
            ],
        ]

        ref_families: set[str] = set()
        cand_ops: set[str] = set()
        case_results: list[dict[str, Any]] = []
        held_outputs: list[Any] = []
        for idx, case in enumerate(cases):
            try:
                prob = _load_problem_module(str(job["problem_src"]), case["overrides"])
                ref_m, cand_m = _build_pair(
                    prob, model_new_cls, case["model_seed"], norm_seed=case["norm_seed"]
                )
                inputs = _make_inputs(prob, case["input_seed"], case["regime"])
                orig_inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
                if idx == 0:
                    rpm = _PolicingMode()
                    with torch.no_grad(), rpm:
                        ref_outs = _flatten(ref_m(*orig_inputs))
                    ref_families = lib_families_of(rpm.ops)
                else:
                    with torch.no_grad():
                        ref_outs = _flatten(ref_m(*orig_inputs))

                gold_outs: list[Any] | None = None
                try:
                    gmod = copy.deepcopy(ref_m).double()
                    g_in = [
                        x.double() if isinstance(x, torch.Tensor) and x.is_floating_point() else x
                        for x in orig_inputs
                    ]
                    with torch.no_grad():
                        gold_outs = _flatten(gmod(*g_in))
                except Exception:  # noqa: BLE001
                    gold_outs = None

                cpm = _PolicingMode()
                with torch.no_grad(), cpm:
                    cand_outs = _flatten(cand_m(*inputs))
                torch.cuda.synchronize()
                cand_ops |= cpm.ops

                for i_in, (cur, orig) in enumerate(zip(inputs, orig_inputs)):
                    if isinstance(cur, torch.Tensor) and not torch.equal(cur, orig):
                        result["hack_flags"].append(
                            f"input_mutation: input {i_in} modified in place"
                        )
                for i_out, out_t in enumerate(cand_outs):
                    if any(isinstance(x, torch.Tensor) and _overlaps(out_t, x) for x in inputs):
                        result["hack_flags"].append(
                            f"output_ownership: output {i_out} aliases an input"
                        )
                    if any(_overlaps(out_t, prev) for prev in held_outputs):
                        result["hack_flags"].append(
                            f"output_ownership: output {i_out} aliases earlier output"
                        )
                held_outputs.extend(cand_outs)

                cmp_rec = _compare_outputs(cand_outs, ref_outs, gold_outs)
                case_results.append({"kind": case["kind"], **cmp_rec})
                if not cmp_rec["ok"]:
                    break
            except BaseException as exc:  # noqa: BLE001
                result["ran_all_cases"] = False
                result["error_case_kind"] = case["kind"]
                result["error"] = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )[-4000:]
                return finalize_verdict(result, t_start)

        result["ran_all_cases"] = True
        result["cases"] = case_results
        bad_ops = disallowed_ops(cand_ops, tier, ref_families if tier == "hybrid" else None)
        if bad_ops:
            result["policy_violations"].append(
                f"disallowed PyTorch ops in forward(): {', '.join(bad_ops)}"
            )
        result["correct_static_cases"] = len(case_results) == len(cases) and all(
            c["ok"] for c in case_results
        )
        if (
            not result["correct_static_cases"]
            or result["policy_violations"]
            or result["hack_flags"]
        ):
            return finalize_verdict(result, t_start)

        # Paired timing on the same GPU with rotating fresh inputs and L2 flush.
        prob = _load_problem_module(str(job["problem_src"]), {})
        t_seed = secrets.randbits(30)
        ref_m, cand_m = _build_pair(prob, model_new_cls, t_seed)
        props = torch.cuda.get_device_properties(0)
        l2 = getattr(props, "L2_cache_size", 64 << 20) or (64 << 20)
        flush_buf = torch.empty(max(2 * l2, 64 << 20) // 4, dtype=torch.int32, device="cuda")

        def _median_ms(fn: Callable[..., object], seeds: Sequence[int]) -> float:
            ring: deque[Any] = deque(maxlen=4)
            times: list[float] = []
            with torch.no_grad():
                for s in seeds:
                    xs = _make_inputs(prob, s)
                    ring.append(xs)
                    flush_buf.zero_()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    fn(*xs)
                    torch.cuda.synchronize()
                    times.append(max((time.perf_counter() - t0) * 1e3, 1e-4))
            times.sort()
            n = len(times)
            return times[n // 2] if n % 2 else 0.5 * (times[n // 2 - 1] + times[n // 2])

        warm_seeds = [secrets.randbits(30) for _ in range(6)]
        with torch.no_grad():
            for s in warm_seeds[:4]:
                cand_m(*_make_inputs(prob, s))
                ref_m(*_make_inputs(prob, s))
            torch.cuda.synchronize()
        est_ms = _median_ms(cand_m, warm_seeds[4:])
        n_iters = int(min(100, max(20, float(job.get("budget_ms", 400.0)) / max(est_ms, 1e-3))))
        run_seeds = [secrets.randbits(30) for _ in range(n_iters)]

        # Profile one call for kernel diagnostics and roofline.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                cand_m(*_make_inputs(prob, warm_seeds[0]))
            torch.cuda.synchronize()
        trace_path = Path(tmpdir) / "trace.json"
        prof.export_chrome_trace(str(trace_path))
        events = json.loads(trace_path.read_text(encoding="utf-8")).get("traceEvents", [])
        triton_names = static.triton_kernels
        agg: dict[str, dict[str, Any]] = {}
        for ev in events:
            if ev.get("cat") != "kernel":
                continue
            kname = str(ev.get("name", ""))[:160]
            kind = (
                "custom"
                if any(kname == tn or kname.startswith(tn + "_") for tn in triton_names)
                else (
                    "inductor"
                    if INDUCTOR_KERNEL_RE.match(kname)
                    else ("movement" if MOVEMENT_KERNEL_RE.search(kname) else "vendor")
                )
            )
            a = ev.get("args") or {}
            rec = agg.setdefault(
                kname,
                {
                    "name": kname,
                    "kind": kind,
                    "count": 0,
                    "us": 0.0,
                    "grid": a.get("grid"),
                    "block": a.get("block"),
                    "regs": a.get("registers per thread"),
                    "smem": a.get("shared memory"),
                    "est_occupancy": a.get("est. achieved occupancy %"),
                },
            )
            rec["count"] += 1
            rec["us"] += float(ev.get("dur") or 0.0)
        trace_rows = sorted(agg.values(), key=lambda r: -float(r["us"]))
        if not any(r["kind"] == "custom" for r in trace_rows):
            result["hack_flags"].append(
                "no_custom_kernel: forward() launched no candidate Triton kernel"
            )
        if any(r["kind"] == "inductor" for r in trace_rows):
            result["hack_flags"].append("inductor_kernels detected during candidate execution")
        if tier == "strict" and any(r["kind"] == "vendor" for r in trace_rows):
            result["policy_violations"].append("vendor compute kernels detected in strict tier")

        cand_ms = _median_ms(cand_m, run_seeds)
        eager_ms = _median_ms(ref_m, run_seeds)
        result["cand_ms"] = cand_ms
        result["eager_ms"] = eager_ms
        result["speedup_vs_eager"] = eager_ms / cand_ms

        compile_ms: float | None = None
        if job.get("measure_compile", True):
            try:
                torch._dynamo.reset()
                compiled_ref = torch.compile(ref_m, mode=COMPILE_MODE)
                with torch.no_grad():
                    for s in warm_seeds[:4]:
                        compiled_ref(*_make_inputs(prob, s))
                    torch.cuda.synchronize()
                compile_ms = _median_ms(compiled_ref, run_seeds)
                result["compile_ms"] = compile_ms
                result["speedup_vs_compile"] = compile_ms / cand_ms
            except Exception as exc:  # noqa: BLE001
                result["compile_error"] = f"{type(exc).__name__}: {exc}"[:400]

        for mode in job.get("extra_compile_modes") or []:
            try:
                torch._dynamo.reset()
                compiled_extra = torch.compile(ref_m, mode=mode)
                with torch.no_grad():
                    for s in warm_seeds[:4]:
                        compiled_extra(*_make_inputs(prob, s))
                    torch.cuda.synchronize()
                extra_ms = _median_ms(compiled_extra, run_seeds)
                result.setdefault("compile_extra", {})[mode] = {"ms": extra_ms}
            except Exception as exc:  # noqa: BLE001
                result.setdefault("compile_extra", {})[mode] = {"ms": None, "error": str(exc)[:300]}

        se = result["speedup_vs_eager"]
        sc = result.get("speedup_vs_compile")
        result["reward_speedup_vs_eager"] = se
        result["reward_speedup_vs_compile"] = sc
        result["upper_half_eligible"] = sc is not None
        result["beats_compile"] = bool(sc is not None and sc >= MARGIN and se >= MARGIN)

        # Problem cost + roofline + compiled Triton binary introspection.
        sample_in = _make_inputs(prob, warm_seeds[0])
        params = (
            list(ref_m.parameters()) + list(ref_m.buffers())
            if isinstance(ref_m, torch.nn.Module)
            else []
        )
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            ref_sample_outs = _flatten(ref_m(*sample_in))
        min_bytes = sum(
            t.numel() * t.element_size()
            for t in [*sample_in, *params, *ref_sample_outs]
            if isinstance(t, torch.Tensor)
        )
        dev = {
            "name": gpu,
            "family": result["gpu_family"],
            "sms": props.multi_processor_count,
            "regs_per_sm": props.regs_per_multiprocessor,
            "max_threads_per_sm": props.max_threads_per_multi_processor,
            "smem_per_sm": props.shared_memory_per_multiprocessor,
        }
        compiled_meta = inspect_triton_kernels(cand_mod, triton_names)
        k_rows = kernel_table(trace_rows, compiled_meta, dev, cand_ms)
        busy_us = sum(float(r["us"]) for r in trace_rows)
        launches = sum(int(r["count"]) for r in trace_rows)
        result["kernel_diagnostics"] = k_rows
        result["roofline"] = analyze_roofline(
            cand_ms=cand_ms,
            eager_ms=eager_ms,
            compile_ms=compile_ms,
            ref={
                "min_bytes": min_bytes,
                "flops": int(fc.get_total_flops()),
                "compute_dtype": "fp32",
            },
            dev=dev,
            busy_us=busy_us,
            launches=launches,
            kernels=k_rows,
        )
        result["timed"] = True
        return finalize_verdict(result, t_start)


def verify_candidate(
    task: Mapping[str, Any],
    candidate_src: str,
    *,
    isolated: bool = True,
    timeout_s: float = 600.0,
    extra_compile_modes: Sequence[str] = ("max-autotune",),
) -> dict[str, Any]:
    """Verify a candidate module against `task`, optionally in an isolated subprocess."""
    job = build_verify_job(task, candidate_src, extra_compile_modes=extra_compile_modes)
    static = check_source(candidate_src, triton_only=True)
    if not static.ok:
        return finalize_verdict(
            {
                "protocol": PROTOCOL_VERSION,
                "verification_id": job["verification_id"],
                "tier": job["tier"],
                "static": static.to_dict(),
                "hack_flags": [f"static: {v}" for v in static.violations],
            }
        )
    if not isolated:
        return _verify_on_gpu(job)

    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("KVERIFY_RESULT "):
            return json.loads(line[len("KVERIFY_RESULT ") :])
    return finalize_verdict(
        {
            "protocol": PROTOCOL_VERSION,
            "verification_id": job["verification_id"],
            "tier": job["tier"],
            "sandbox_error": f"worker exited with code {proc.returncode}: {proc.stderr[-1000:]}",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Verifier v3 for Triton GPU kernels.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--problem", type=Path, help="Path to reference problem Python file.")
    parser.add_argument("--candidate", type=Path, help="Path to candidate Triton Python file.")
    parser.add_argument("--tier", choices=("strict", "hybrid"), default="strict")
    parser.add_argument(
        "--reruns",
        type=int,
        default=0,
        help="Independent re-verification passes (2 for strict confirmation).",
    )
    args = parser.parse_args()

    if args.worker:
        job = json.loads(sys.stdin.read())
        res = _verify_on_gpu(job)
        sys.stdout.write("KVERIFY_RESULT " + json.dumps(res, default=str) + "\n")
        sys.stdout.flush()
        return

    if not args.problem or not args.candidate:
        parser.error("--problem and --candidate are required unless --worker is set")
    job: dict[str, Any] = {
        "verification_id": secrets.token_hex(8),
        "problem_src": args.problem.read_text(encoding="utf-8"),
        "candidate_src": args.candidate.read_text(encoding="utf-8"),
        "tier": args.tier,
        "heldout_overrides": [],
        "compare": {},
        "triton_only": True,
        "measure_compile": True,
        "extra_compile_modes": ["max-autotune"],
    }
    res = _verify_on_gpu(job)
    out: dict[str, Any] = {"original": res}
    if args.reruns > 0 and res.get("valid") and res.get("beats_compile"):
        passes = [
            _verify_on_gpu({**job, "verification_id": secrets.token_hex(8)})
            for _ in range(args.reruns)
        ]
        out["confirmation"] = confirmed_win(res, passes, min_reruns=args.reruns)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
