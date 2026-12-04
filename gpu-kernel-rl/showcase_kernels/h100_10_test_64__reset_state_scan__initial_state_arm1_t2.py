# Verified H100 Triton Kernel #10: test_64/reset_state_scan/initial_state
# Checkpoint: arm1 (turn 2)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.478x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.967x
# Audit: correct (stable softplus, reset, and initial-state handling; 2.97x vs CUDA-graph compile, 2.48x vs graph-free).

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _scan_kernel(a_ptr, x_ptr, b_ptr, h_ptr, o_ptr,
                 T, D, BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    hv = tl.load(h_ptr + pid_b * D + offs, mask=mask, other=0.0)
    y = tl.zeros([BLOCK_D], dtype=tl.float32)
    alive = offs < D  # no reset seen yet (per element)
    e = tl.full([BLOCK_D], 1.0, dtype=tl.float32)  # exp(decay_t)
    base_b = pid_b * T * D
    for t in range(0, T):
        p = base_b + t * D + offs
        at = tl.load(a_ptr + p, mask=mask, other=0.0)
        bt = tl.load(b_ptr + p, mask=mask, other=0.0)
        xt = tl.load(x_ptr + p, mask=mask, other=0.0)
        r = bt > 1.0
        # softplus, numerically stable: max(a,0) + log1p(exp(-|a|))
        sp = tl.maximum(at, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(at)))
        g = tl.exp(-sp)
        y = xt + tl.where(r, 0.0, g * y)
        e = e * g
        alive = alive & (~r)
        out = y + tl.where(alive, e * hv, 0.0)
        tl.store(o_ptr + p, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, a, x, b, h):
        B, T, D = a.shape
        out = torch.empty((B, T, D), dtype=a.dtype, device=a.device)
        _scan_kernel[(B, (D + 127) // 128)](a, x, b, h, out, T, D, BLOCK_D=128)
        return out
