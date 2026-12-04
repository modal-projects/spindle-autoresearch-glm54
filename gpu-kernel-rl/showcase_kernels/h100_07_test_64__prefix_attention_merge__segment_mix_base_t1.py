# Verified H100 Triton Kernel #7: test_64/prefix_attention_merge/segment_mix
# Checkpoint: base (turn 1)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.575x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.215x
# Audit: correct (2.21x vs CUDA-graph compile, 2.57x vs graph-free; IEEE tl.dot).

import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dual_attn_kernel(
    q_ptr, k1_ptr, v1_ptr, k2_ptr, v2_ptr, out_ptr,
    N, D, scale,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * N * D
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    mn = offs_n < N
    ld_mask = mn[:, None] & md[None, :]

    ptrs = base + offs_n[:, None] * D + offs_d[None, :]

    q = tl.load(q_ptr + ptrs, mask=ld_mask, other=0.0)
    k1 = tl.load(k1_ptr + ptrs, mask=ld_mask, other=0.0)
    k2 = tl.load(k2_ptr + ptrs, mask=ld_mask, other=0.0)
    v1 = tl.load(v1_ptr + ptrs, mask=ld_mask, other=0.0)
    v2 = tl.load(v2_ptr + ptrs, mask=ld_mask, other=0.0)

    s1 = tl.dot(q, tl.trans(k1), input_precision="ieee") * scale
    s2 = tl.dot(q, tl.trans(k2), input_precision="ieee") * scale

    neg_inf = float("-inf")
    col_mask = offs_n[None, :] < N
    s1 = tl.where(col_mask, s1, neg_inf)
    s2 = tl.where(col_mask, s2, neg_inf)

    m = tl.max(tl.maximum(s1, s2), axis=1)
    m = tl.where(m == neg_inf, 0.0, m)

    p1 = tl.exp(s1 - m[:, None])
    p2 = tl.exp(s2 - m[:, None])

    dsum = tl.sum(p1, axis=1) + tl.sum(p2, axis=1)
    inv = 1.0 / tl.where(dsum == 0.0, 1.0, dsum)

    acc1 = tl.dot(p1, v1, input_precision="ieee")
    acc2 = tl.dot(p2, v2, input_precision="ieee")

    a = acc1 * inv[:, None]
    b = acc2 * inv[:, None]
    q_sig = tl.sigmoid(q)
    out = a * q_sig + b

    tl.store(out_ptr + ptrs, out, mask=ld_mask)


def _pow2(x):
    return max(16, triton.next_power_of_2(max(int(x), 1)))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k1, v1, k2, v2):
        B, H, N, D = q.shape
        qc = q.contiguous()
        k1c = k1.contiguous()
        v1c = v1.contiguous()
        k2c = k2.contiguous()
        v2c = v2.contiguous()
        out = torch.empty_like(qc)
        scale = 1.0 / math.sqrt(D)
        BLOCK_N = _pow2(N)
        BLOCK_D = _pow2(D)
        _dual_attn_kernel[(B * H,)](
            qc, k1c, v1c, k2c, v2c, out,
            N, D, scale,
            BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
            num_warps=4, num_stages=2,
        )
        return out
