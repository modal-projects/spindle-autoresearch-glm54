# Verified B200 Triton Kernel #1: test_64/stateful_delta_across_chunks/last_query
# Checkpoint: arm3 (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 6.853x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.601x
# Audit: correct. Lead with CUDA-graph compile speedup (2.60x); 6.85x is vs graph-free compile.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rnn_kernel(q_ptr, k_ptr, v_ptr, s_ptr, out_ptr,
                CT, D, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    mm = m[:, None] & m[None, :]
    s_base = s_ptr + pid * D * D
    # stateT = state transposed, so per-row ops use the contiguous axis
    stateT = tl.load(s_base + offs[None, :] * D + offs[:, None], mask=mm, other=0.0).to(tl.float32)
    kv_base = pid * CT * D
    for ct in range(0, CT):
        kt = tl.load(k_ptr + kv_base + ct * D + offs, mask=m, other=0.0).to(tl.float32)
        nrm = tl.sqrt(tl.sum(kt * kt, axis=0))
        kt = kt / tl.maximum(nrm, 1e-12)
        val = tl.load(v_ptr + kv_base + ct * D + offs, mask=m, other=0.0).to(tl.float32)
        pred = tl.sum(stateT * kt[None, :], axis=1)
        err = val - pred
        stateT = stateT * 0.99 + (0.5 * err)[:, None] * kt[None, :]
    qv = tl.load(q_ptr + kv_base + (CT - 1) * D + offs, mask=m, other=0.0).to(tl.float32)
    out = tl.sum(stateT * qv[None, :], axis=1)
    tl.store(out_ptr + pid * D + offs, out.to(out_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v, state):
        B, C, T, D = q.shape
        if not q.is_contiguous():
            q = q.contiguous()
        if not k.is_contiguous():
            k = k.contiguous()
        if not v.is_contiguous():
            v = v.contiguous()
        if not state.is_contiguous():
            state = state.contiguous()
        out = torch.empty((B, D), dtype=q.dtype, device=q.device)
        bd = 16
        while bd < D:
            bd <<= 1
        _rnn_kernel[(B,)](q, k, v, state, out, C * T, D,
                          BLOCK_D=bd, num_warps=2)
        return out
