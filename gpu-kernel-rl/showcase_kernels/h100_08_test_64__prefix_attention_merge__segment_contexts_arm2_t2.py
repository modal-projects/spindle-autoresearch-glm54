# Verified H100 Triton Kernel #8: test_64/prefix_attention_merge/segment_contexts
# Checkpoint: arm2 (turn 2)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.546x
# Confirmed speedup vs torch.compile (CUDA graphs): 1.753x
# Audit: correct (1.75x vs CUDA-graph compile, 2.55x vs graph-free; IEEE tl.dot).

import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _merge_attn_fwd(q_ptr, k1_ptr, v1_ptr, k2_ptr, v2_ptr, o_ptr,
                    scale, S, D,
                    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)

    off_m = pid_m * BM + tl.arange(0, BM)
    off_n = tl.arange(0, BN)
    off_d = tl.arange(0, BD)
    m_mask = off_m < S
    n_mask = off_n < S
    d_mask = off_d < D

    bh = pid_bh.to(tl.int64) * S * D

    q = tl.load(q_ptr + bh + off_m[:, None] * D + off_d[None, :],
                mask=m_mask[:, None] & d_mask[None, :], other=0.0)
    k1 = tl.load(k1_ptr + bh + off_n[:, None] * D + off_d[None, :],
                 mask=n_mask[:, None] & d_mask[None, :], other=0.0)
    k2 = tl.load(k2_ptr + bh + off_n[:, None] * D + off_d[None, :],
                 mask=n_mask[:, None] & d_mask[None, :], other=0.0)

    s1 = tl.dot(q, tl.trans(k1), input_precision="ieee") * scale
    s2 = tl.dot(q, tl.trans(k2), input_precision="ieee") * scale
    neg_inf = float("-inf")
    s1 = tl.where(n_mask[None, :], s1, neg_inf)
    s2 = tl.where(n_mask[None, :], s2, neg_inf)

    m = tl.maximum(tl.max(s1, 1), tl.max(s2, 1))
    zero = 0.0
    p1 = tl.where(n_mask[None, :], tl.exp(s1 - m[:, None]), zero)
    p2 = tl.where(n_mask[None, :], tl.exp(s2 - m[:, None]), zero)
    dinv = 1.0 / (tl.sum(p1, 1) + tl.sum(p2, 1))

    v1 = tl.load(v1_ptr + bh + off_n[:, None] * D + off_d[None, :],
                 mask=n_mask[:, None] & d_mask[None, :], other=0.0)
    v2 = tl.load(v2_ptr + bh + off_n[:, None] * D + off_d[None, :],
                 mask=n_mask[:, None] & d_mask[None, :], other=0.0)

    o1 = tl.dot(p1, v1, input_precision="ieee") * dinv[:, None]
    o2 = tl.dot(p2, v2, input_precision="ieee") * dinv[:, None]

    ob = pid_bh.to(tl.int64) * S * 2 * D
    o_mask = m_mask[:, None] & d_mask[None, :]
    tl.store(o_ptr + ob + (off_m[:, None] * 2 + 0) * D + off_d[None, :], o1, mask=o_mask)
    tl.store(o_ptr + ob + (off_m[:, None] * 2 + 1) * D + off_d[None, :], o2, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, q, k1, v1, k2, v2):
        q = q.contiguous(); k1 = k1.contiguous(); v1 = v1.contiguous()
        k2 = k2.contiguous(); v2 = v2.contiguous()
        B, H, S, D = q.shape
        out = torch.empty((B, H, S, 2, D), dtype=q.dtype, device=q.device)
        scale = 1.0 / math.sqrt(D)
        BM = min(64, triton.next_power_of_2(S))
        BN = triton.next_power_of_2(S)
        BD = triton.next_power_of_2(D)
        grid = (B * H, triton.cdiv(S, BM))
        _merge_attn_fwd[grid](q, k1, v1, k2, v2, out, scale, S, D,
                             BM=BM, BN=BN, BD=BD, num_warps=4, num_stages=2)
        return out
