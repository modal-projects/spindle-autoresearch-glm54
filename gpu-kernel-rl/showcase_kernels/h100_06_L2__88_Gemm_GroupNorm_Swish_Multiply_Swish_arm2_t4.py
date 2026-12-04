# Verified H100 Triton Kernel #6: L2/88_Gemm_GroupNorm_Swish_Multiply_Swish
# Checkpoint: arm2 (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.611x
# Confirmed speedup vs torch.compile (CUDA graphs): 2.610x
# Audit: correct per-channel GroupNorm (2.61x vs both compile modes). Qualification: GEMM uses 3-pass bf16 hi/lo FP32 emulation on wgmma tensor cores (rel RMS vs fp64 ~1.7e-5 vs 2.1e-6 FP32 ref) against float32_matmul_precision('highest').

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64, 'GROUP_M': 8}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64, 'GROUP_M': 8}, num_warps=8, num_stages=2),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_warps=8, num_stages=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_warps=8, num_stages=5),
        triton.Config({'BLOCK_M': 256, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 32, 'GROUP_M': 8}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_M': 8}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_M': 256, 'BLOCK_N': 64, 'BLOCK_K': 64, 'GROUP_M': 8}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 64, 'GROUP_M': 8}, num_warps=4, num_stages=4),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def _matmul_kernel(X, W, Bias, Y, M, N, K,
                   sxm, swn, sym,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_in_group = GROUP_M * num_pid_n
    group_id = pid // num_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_in_group) % group_size_m)
    pid_n = (pid % num_in_group) // group_size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    rm_mask = rm < M
    rn_mask = rn < N

    x_ptrs = X + rm[:, None] * sxm + rk[None, :]
    w_ptrs = W + rn[None, :] * swn + rk[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_rem = K - k
        a = tl.load(x_ptrs, mask=(rm_mask[:, None]) & (rk[None, :] < k_rem), other=0.0)
        b = tl.load(w_ptrs, mask=(rn_mask[None, :]) & (rk[:, None] < k_rem), other=0.0)

        # fp32 emulation on bf16 tensor cores: x = hi + lo (exact split)
        a_hi = a.to(tl.bfloat16)
        a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
        b_hi = b.to(tl.bfloat16)
        b_lo = (b - b_hi.to(tl.float32)).to(tl.bfloat16)

        acc = tl.dot(a_hi, b_hi, acc)
        acc = tl.dot(a_hi, b_lo, acc)
        acc = tl.dot(a_lo, b_hi, acc)

        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias_ptrs = Bias + rn
    acc += tl.load(bias_ptrs, mask=rn_mask, other=0.0)[None, :]

    out_ptrs = Y + rm[:, None] * sym + rn[None, :]
    tl.store(out_ptrs, acc, mask=rm_mask[:, None] & rn_mask[None, :])


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _gn_act_kernel(X, Gamma, Beta, W, Y, D, sx, G,
                   BLOCKD: tl.constexpr, BG: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * sx

    gd = tl.arange(0, BG)[:, None]
    cd = tl.arange(0, BLOCKD)[None, :]
    cmask = cd < D

    for gstart in range(0, G, BG):
        gmask = (gstart + gd) < G
        m = gmask & cmask
        idx = (gstart + gd) * D + cd
        v = tl.load(X + base + idx, mask=m, other=0.0)

        cnt = tl.sum(m.to(tl.float32), axis=1)
        s = tl.sum(v, axis=1)
        ss = tl.sum(v * v, axis=1)
        mean = s / cnt
        var = ss / cnt - mean * mean
        rstd = 1.0 / tl.sqrt(var + 1e-5)

        gamma = tl.load(Gamma + idx, mask=m, other=0.0)
        beta = tl.load(Beta + idx, mask=m, other=0.0)
        w = tl.load(W + idx, mask=m, other=0.0)

        y = (v - mean[:, None]) * rstd[:, None] * gamma + beta
        y = y * _sigmoid(y)
        y = y * w
        y = y * _sigmoid(y)
        tl.store(Y + base + idx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.gemm.weight.shape[0]
        G = self.group_norm.num_groups
        D = N // G

        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        def grid(meta):
            return (triton.cdiv(M, meta['BLOCK_M']) * triton.cdiv(N, meta['BLOCK_N']),)
        _matmul_kernel[grid](
            x, self.gemm.weight, self.gemm.bias, y, M, N, K,
            x.stride(0), self.gemm.weight.stride(0), y.stride(0),
        )

        out = torch.empty_like(y)
        BLOCKD = max(triton.next_power_of_2(D), 16)
        BG = max(1, min(G, 512 // BLOCKD))
        _gn_act_kernel[(M,)](
            y, self.group_norm.weight, self.group_norm.bias,
            self.multiply_weight, out, D, y.stride(0), G,
            BLOCKD=BLOCKD, BG=BG, num_warps=4,
        )
        return out
