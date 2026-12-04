# Verified B200 Triton Kernel #3: test_64/stateful_delta_across_chunks/final_state
# Checkpoint: arm3 (turn 3)
# Confirmed speedup vs torch.compile (no-cudagraphs): 6.267x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.404x
# Audit: correct. Lead with CUDA-graph compile speedup (2.40x); 6.27x is vs graph-free compile.

import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _step_kernel(K, V, S, O,
                 C, T, D,
                 sk_n, sk_c, sk_t,
                 ss_n,
                 BD: tl.constexpr):
    n = tl.program_id(0)
    offs = tl.arange(0, BD)
    mask = offs < D
    sp = S + n * ss_n
    s = tl.load(sp + offs[:, None] * D + offs[None, :],
                mask=mask[:, None] & mask[None, :], other=0.0)
    total = C * T
    for ct in range(total):
        c = ct // T
        t = ct % T
        kp = K + n * sk_n + c * sk_c + t * sk_t + offs
        kt = tl.load(kp, mask=mask, other=0.0)
        nrm = tl.sqrt(tl.sum(kt * kt, axis=0))
        kt = kt / nrm
        val = tl.load(V + n * sk_n + c * sk_c + t * sk_t + offs,
                      mask=mask, other=0.0)
        pred = tl.sum(kt[:, None] * s, axis=0)
        err = val - pred
        s = 0.99 * s + kt[:, None] * (0.5 * err[None, :])
    op = O + n * ss_n
    tl.store(op + offs[:, None] * D + offs[None, :], s,
             mask=mask[:, None] & mask[None, :])

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v, state):
        N, C, T, D = k.shape
        out = torch.empty_like(state)
        BD = triton.next_power_of_2(D)
        _step_kernel[(N,)](k, v, state, out,
                           C, T, D,
                           k.stride(0), k.stride(1), k.stride(2),
                           state.stride(0),
                           BD=BD)
        return out
