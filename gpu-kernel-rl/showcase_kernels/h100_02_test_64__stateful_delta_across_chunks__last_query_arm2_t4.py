# Verified H100 Triton Kernel #2: test_64/stateful_delta_across_chunks/last_query
# Checkpoint: arm2 (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 6.911x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.728x
# Audit: correct. Lead with CUDA-graph compile speedup (2.73x); 6.91x is vs graph-free compile. Caches precompiled Triton handle via warmup() to reduce host dispatch.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_fwd(Q, K, V, S_in, Out,
               SQB, SKB, SVB, SSB,
               C, T, DK, DV, TDV,
               BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr):
    b = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = tl.arange(0, BLOCK_V)
    mv = offs_v < DV
    mk = offs_k < DK

    S = tl.load(S_in + b * SSB + offs_k[:, None] * DV + offs_v[None, :],
                mask=mk[:, None] & mv[None, :], other=0.0).to(tl.float32)

    q_base = Q + b * SQB
    k_base = K + b * SKB
    v_base = V + b * SVB
    qcv_off = (C * T - 1) * DK

    for c in range(C):
        for t in range(T):
            off = c * T + t
            kt = tl.load(k_base + off * DK + offs_k, mask=mk, other=0.0).to(tl.float32)
            nrm = tl.sqrt(tl.sum(kt * kt, axis=0))
            nrm = tl.maximum(nrm, 1e-12)
            kt = kt / nrm
            val = tl.load(v_base + off * DV + offs_v, mask=mv, other=0.0).to(tl.float32)
            prod = tl.sum(kt[:, None] * S, axis=0)
            err = val - prod
            S = S * 0.99 + 0.5 * kt[:, None] * err[None, :]

    qv = tl.load(q_base + qcv_off + offs_k, mask=mk, other=0.0).to(tl.float32)
    out = tl.sum(qv[:, None] * S, axis=0)
    tl.store(Out + b * TDV + offs_v, out, mask=mv)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self._kc = {}

    def forward(self, q, k, v, state):
        B, C, T, DK = q.shape
        DV = state.shape[-1]
        out = torch.empty((B, DV), dtype=torch.float32, device=q.device)
        if not q.is_contiguous():
            q = q.contiguous()
        if not k.is_contiguous():
            k = k.contiguous()
        if not v.is_contiguous():
            v = v.contiguous()
        if not state.is_contiguous():
            state = state.contiguous()
        BK = triton.next_power_of_2(max(DK, 1))
        BV = triton.next_power_of_2(max(DV, 1))
        SQB = C * T * DK
        SSB = DK * DV
        key = (C, T, DK, DV, q.device.index)
        ck = self._kc.get(key)
        if ck is not None:
            try:
                ck[(B, 1, 1)](q, k, v, state, out,
                              SQB, SQB, SQB, SSB, C, T, DK, DV, DV,
                              BK, BV)
                return out
            except Exception:
                self._kc.pop(key, None)
        _fused_fwd[(B,)](
            q, k, v, state, out,
            SQB, SQB, SQB, SSB, C, T, DK, DV, DV,
            BLOCK_K=BK, BLOCK_V=BV, num_warps=4)
        if ck is None:
            try:
                ck = _fused_fwd.warmup(
                    q, k, v, state, out,
                    SQB, SQB, SQB, SSB, C, T, DK, DV, DV,
                    BLOCK_K=BK, BLOCK_V=BV, num_warps=4, grid=(1,))
                self._kc[key] = ck
            except Exception:
                pass
        return out
