# Verified B200 Triton Kernel #2: test_64/stateful_delta_across_chunks/checkpoint_stream
# Checkpoint: arm3 (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 6.491x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.578x
# Audit: correct. Lead with CUDA-graph compile speedup (2.58x); 6.49x is vs graph-free compile.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _main(K, V, Q, S, CP, OUT,
          C: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
          BD: tl.constexpr, BJ: tl.constexpr):
    b = tl.program_id(0)
    jb = tl.program_id(1)
    offs_i = tl.arange(0, BD)
    mi = offs_i < D
    offs_j = jb * BJ + tl.arange(0, BJ)
    mj = offs_j < D
    m2 = mi[:, None] & mj[None, :]
    s = tl.load(S + b * D * D + offs_i[:, None] * D + offs_j[None, :],
                mask=m2, other=0.0)
    kbase = K + b * C * T * D
    vbase = V + b * C * T * D
    for c in range(C):
        for t in range(T):
            kt = tl.load(kbase + (c * T + t) * D + offs_i, mask=mi, other=0.0)
            kt = kt * (1.0 / tl.sqrt(tl.sum(kt * kt, 0)))
            val = tl.load(vbase + (c * T + t) * D + offs_j, mask=mj, other=0.0)
            alpha = tl.sum(s * kt[:, None], 0)
            err = val - alpha
            s = s * 0.99 + kt[:, None] * (0.5 * err[None, :])
        tl.store(CP + (b * C + c) * D * D + offs_i[:, None] * D + offs_j[None, :],
                 s, mask=m2)
    q = tl.load(Q + b * C * T * D + (C * T - 1) * D + offs_i, mask=mi, other=0.0)
    out = tl.sum(s * q[:, None], 0)
    tl.store(OUT + b * D + offs_j, out, mask=mj)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._cache = None

    def forward(self, q, k, v, state):
        B, C, T, D = q.shape
        cp = torch.empty((B, C, D, D), dtype=q.dtype, device=q.device)
        out = torch.empty((B, D), dtype=q.dtype, device=q.device)
        if self._cache is None or self._cache[0] != D:
            BD = triton.next_power_of_2(D)
            BJ = min(BD, 32)
            self._cache = (D, BD, BJ, triton.cdiv(D, BJ))
        _, BD, BJ, GJ = self._cache
        _main[(B, GJ)](k, v, q, state, cp, out, C, T, D, BD, BJ, num_warps=2)
        return out, cp
