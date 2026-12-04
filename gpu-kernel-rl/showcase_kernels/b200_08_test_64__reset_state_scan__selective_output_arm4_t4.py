# Verified B200 Triton Kernel #8: test_64/reset_state_scan/selective_output
# Checkpoint: arm4 (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.253x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.808x
# Audit: correct (2.81x vs CUDA-graph compile, 2.25x vs graph-free).

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _decay_scan_kernel(A, X, Bp, Y, BD, D, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < BD
    bb = offs // D
    ff = offs - bb * D
    base = bb * (S * D) + ff

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for t in range(0, S):
        idx = base + t * D
        at = tl.load(A + idx, mask=m, other=0.0)
        xt = tl.load(X + idx, mask=m, other=0.0)
        bt = tl.load(Bp + idx, mask=m, other=0.0)
        sp = tl.maximum(at, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(at)))
        dec = tl.exp(-sp)
        reset = bt > 1.0
        acc = tl.where(reset, xt, dec * acc + xt)
        tl.store(Y + idx, acc * tl.sigmoid(bt), mask=m)


class ModelNew(nn.Module):
    def forward(self, a, x, b, h):
        B, S, D = x.shape
        BD = B * D
        BLOCK = 64
        y = torch.empty_like(x)
        _decay_scan_kernel[((BD + BLOCK - 1) // BLOCK,)](
            a, x, b, y, BD, D, S, BLOCK=BLOCK, num_warps=1
        )
        return y
