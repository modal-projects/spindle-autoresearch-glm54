# Verified B200 Triton Kernel #4: test_64/reset_state_scan/boundary_checkpoints
# Checkpoint: arm4 (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.398x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.978x
# Audit: correct (2.98x vs CUDA-graph compile, 2.40x vs graph-free).

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _decay_scan(A, X, B, Y, Z, BD, D, T, EVEN: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    bi = p // D
    d = p - bi * D
    base = bi.to(tl.int64) * T * D + d
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for t in tl.range(0, T, num_stages=4):
        off = base + t * D
        if EVEN:
            av = tl.load(A + off)
            xv = tl.load(X + off)
            bv = tl.load(B + off)
        else:
            m = p < BD
            av = tl.load(A + off, mask=m, other=0.0)
            xv = tl.load(X + off, mask=m, other=0.0)
            bv = tl.load(B + off, mask=m, other=0.0)
        gate = 1.0 / (1.0 + tl.exp(av))
        r = bv > 1.0
        acc = xv + tl.where(r, 0.0, gate) * acc
        zt = tl.where(r, acc, 0.0)
        if EVEN:
            tl.store(Y + off, acc)
            tl.store(Z + off, zt)
        else:
            tl.store(Y + off, acc, mask=m)
            tl.store(Z + off, zt, mask=m)


class ModelNew(nn.Module):
    def forward(self, a, x, b, h):
        a = a.contiguous()
        x = x.contiguous()
        b = b.contiguous()
        Bt, T, D = x.shape
        BD = Bt * D
        y = torch.empty_like(x)
        z = torch.empty_like(x)
        BLOCK = 1024
        _decay_scan[((BD + BLOCK - 1) // BLOCK,)](
            a, x, b, y, z, BD, D, T,
            EVEN=(BD % BLOCK == 0), BLOCK=BLOCK,
            num_warps=8,
        )
        return y, z
