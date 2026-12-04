# Verified B200 Triton Kernel #6: test_64/reset_state_scan/initial_state
# Checkpoint: arm4 (turn 2)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.368x
# Confirmed speedup vs torch.compile (CUDA graphs): 3.060x
# Audit: correct (3.06x vs CUDA-graph compile, 2.37x vs graph-free).

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_attn_scan(A, X, Bt, H, O, T: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    ndb = tl.cdiv(D, BD)
    bi = pid // ndb
    di = pid % ndb
    off = di * BD + tl.arange(0, BD)
    dm = off < D
    bb = bi.to(tl.int64) * T * D
    hval = tl.load(H + bi.to(tl.int64) * D + off, mask=dm, other=0.0)
    dec = tl.zeros([BD], dtype=tl.float32)
    s = tl.zeros([BD], dtype=tl.float32)
    flag = tl.where(dm, 1.0, 0.0)
    for t in tl.range(0, T):
        idx = bb + t * D + off
        at = tl.load(A + idx, mask=dm, other=0.0)
        xt = tl.load(X + idx, mask=dm, other=0.0)
        bt = tl.load(Bt + idx, mask=dm, other=0.0)
        sp = tl.maximum(at, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(at)))
        reset = bt > 1.0
        e = tl.exp(-sp)
        s = tl.where(reset, xt, e * s + xt)
        dec -= sp
        flag = tl.where(reset, 0.0, flag)
        tl.store(O + idx, s + tl.exp(dec) * flag * hval, mask=dm)


class ModelNew(nn.Module):
    def forward(self, a, x, b, h):
        B, T, D = x.shape
        BD = 128 if D >= 128 else triton.next_power_of_2(max(D, 1))
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        _linear_attn_scan[(B * ((D + BD - 1) // BD),)](
            a, x, b, h, out, T=T, D=D, BD=BD, num_warps=4)
        return out
