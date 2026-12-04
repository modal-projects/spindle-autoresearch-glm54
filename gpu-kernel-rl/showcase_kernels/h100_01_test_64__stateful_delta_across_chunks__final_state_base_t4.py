# Verified H100 Triton Kernel #1: test_64/stateful_delta_across_chunks/final_state
# Checkpoint: base (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 7.310x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.647x
# Audit: correct (16x16/24x24 state in registers across 24 steps). Lead with CUDA-graph compile speedup (2.65x); 7.31x is vs graph-free compile.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _delta_step_kernel(K, V, S, O, C, T, D, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    mm = m[:, None] & m[None, :]

    sbase = S + pid * D * D
    state = tl.load(sbase + offs[:, None] * D + offs[None, :], mask=mm, other=0.0)

    kv = pid.to(tl.int64) * (C * T * D)
    for s in range(0, C * T):
        kt = tl.load(K + kv + s * D + offs, mask=m, other=0.0)
        kt = kt / tl.sqrt(tl.sum(kt * kt, axis=0))
        val = tl.load(V + kv + s * D + offs, mask=m, other=0.0)
        err = val - tl.sum(state * kt[:, None], axis=0)
        state = state * 0.99 + 0.5 * kt[:, None] * err[None, :]

    tl.store(O + pid * D * D + offs[:, None] * D + offs[None, :], state, mask=mm)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._launch = _delta_step_kernel
        self._empty_like = torch.empty_like

    def forward(self, q, k, v, state):
        shp = k.shape
        out = self._empty_like(state)
        D = shp[3]
        BD = 1 << (D - 1).bit_length() if D > 1 else 2
        self._launch[(shp[0],)](k, v, state, out, shp[1], shp[2], D, BD,
                                num_warps=2)
        return out
