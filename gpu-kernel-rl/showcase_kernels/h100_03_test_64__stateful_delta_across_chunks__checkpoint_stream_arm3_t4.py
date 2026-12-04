# Verified H100 Triton Kernel #3: test_64/stateful_delta_across_chunks/checkpoint_stream
# Checkpoint: arm3 (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 6.376x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.394x
# Audit: correct. Lead with CUDA-graph compile speedup (2.39x); 6.38x is vs graph-free compile.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rnn_kernel(q_ptr, k_ptr, v_ptr, state_ptr, out_ptr, ckpt_ptr,
                 C, T, D: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BD)
    mask = offs < D
    sp = state_ptr + pid * D * D
    state = tl.load(sp + offs[:, None] * D + offs[None, :],
                    mask=mask[:, None] & mask[None, :], other=0.0)
    for c in range(C):
        for t in range(T):
            idx = ((pid * C + c) * T + t) * D
            kt = tl.load(k_ptr + idx + offs, mask=mask, other=0.0)
            val = tl.load(v_ptr + idx + offs, mask=mask, other=0.0)
            nrm = tl.sqrt(tl.sum(kt * kt, 0))
            kt = kt / nrm
            s = tl.sum(kt[:, None] * state, 0)
            err = val - s
            state = state * 0.99 + 0.5 * kt[:, None] * err[None, :]
        cp = ckpt_ptr + (pid * C + c) * D * D
        tl.store(cp + offs[:, None] * D + offs[None, :], state,
                 mask=mask[:, None] & mask[None, :])
    qidx = ((pid * C + C - 1) * T + (T - 1)) * D
    qv = tl.load(q_ptr + qidx + offs, mask=mask, other=0.0)
    o = tl.sum(qv[:, None] * state, 0)
    tl.store(out_ptr + pid * D + offs, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v, state):
        B = q.shape[0]
        C = q.shape[1]
        T = q.shape[2]
        D = q.shape[3]
        k = k.contiguous()
        v = v.contiguous()
        state = state.contiguous()
        out = torch.empty(B, D, dtype=q.dtype, device=q.device)
        ckpt = torch.empty(B, C, D, D, dtype=q.dtype, device=q.device)
        BD = 1 << (D - 1).bit_length()
        _rnn_kernel[(B,)](q, k, v, state, out, ckpt, C, T, D, BD)
        return out, ckpt
