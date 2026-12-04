# Verified B200 Triton Kernel #10: L3/48_Mamba2ReturnY
# Checkpoint: arm4 (turn 2)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.065x
# Confirmed speedup vs torch.compile (CUDA graphs): 1.053x
# Audit: correct chunked SSD with IEEE tl.dot. Lead with CUDA-graph compile speedup (1.05x); 2.07x is vs graph-free compile.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ssd_kernel(Xp, Ap, Bp, Cp, Yp, Ip,
                T, L, DH, NS, H,
                BL: tl.constexpr, PP: tl.constexpr, PN: tl.constexpr,
                HAS_INIT: tl.constexpr):
    pid = tl.program_id(0)
    bi = pid // H
    hi = pid % H
    l = tl.arange(0, BL)
    n = tl.arange(0, PN)
    p = tl.arange(0, PP)
    lm = l < L
    nm = n < NS
    pm = p < DH

    if HAS_INIT:
        so = ((bi * H + hi) * DH + p)[:, None] * NS + n[None, :]
        S = tl.load(Ip + so, mask=pm[:, None] & nm[None, :], other=0.0)
    else:
        S = tl.zeros((PP, PN), dtype=tl.float32)

    NC = T // L
    for z in range(0, NC):
        tb = z * L
        a_off = (bi * T + tb + l) * H + hi
        av = tl.load(Ap + a_off, mask=lm, other=0.0)
        acs = tl.cumsum(av, 0)
        tot = tl.sum(av, 0)

        xo = ((bi * T + tb + l)[:, None] * H + hi) * DH + p[None, :]
        Xm = tl.load(Xp + xo, mask=lm[:, None] & pm[None, :], other=0.0)
        bo = ((bi * T + tb + l)[:, None] * H + hi) * NS + n[None, :]
        Bm = tl.load(Bp + bo, mask=lm[:, None] & nm[None, :], other=0.0)
        Cm = tl.load(Cp + bo, mask=lm[:, None] & nm[None, :], other=0.0)

        D = tl.dot(Cm, tl.trans(Bm), input_precision="ieee")  # [BL,BL]
        diff = acs[:, None] - acs[None, :]
        M = tl.where(l[:, None] >= l[None, :], D * tl.exp(diff), 0.0)
        Yd = tl.dot(M, Xm, input_precision="ieee")  # [BL,PP]

        dec = tl.exp(tot - acs)
        Bd = Bm * dec[:, None]
        cs = tl.dot(tl.trans(Xm), Bd, input_precision="ieee")  # [PP,PN]

        Yo = tl.dot(Cm, tl.trans(S), input_precision="ieee")  # [BL,PP]
        out = Yd + tl.exp(acs)[:, None] * Yo
        tl.store(Yp + xo, out, mask=lm[:, None] & pm[None, :])

        S = tl.exp(tot) * S + cs


class ModelNew(nn.Module):
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        super().__init__()
        assert seq_length % block_len == 0
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len
        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.BL = max(16, triton.next_power_of_2(block_len))
        self.PP = max(16, triton.next_power_of_2(d_head))
        self.PN = max(16, triton.next_power_of_2(d_state))

    def forward(self, X, initial_states=None):
        b, T, h, dh = X.shape
        ns = self.d_state
        Y = torch.empty_like(X)
        if initial_states is not None:
            init = initial_states.contiguous()
            ip = init
            hi = True
        else:
            ip = X
            hi = False
        _ssd_kernel[(b * h,)](
            X, self.A, self.B, self.C, Y, ip,
            T, self.block_len, dh, ns, h,
            BL=self.BL, PP=self.PP, PN=self.PN, HAS_INIT=hi,
            num_warps=4,
        )
        return Y
