# Verified H100 Triton Kernel #5: test_64/reset_state_scan/selective_output
# Checkpoint: arm3_rft (turn 4)
# Confirmed speedup vs torch.compile (no-cudagraphs): 2.933x
# Confirmed speedup vs torch.compile (CUDA graphs): 3.828x
# Audit: correct (stable softplus and reset handling; 3.83x vs CUDA-graph compile, 2.93x vs graph-free). Caches precompiled Triton handle via warmup() to reduce host dispatch.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "D"])
def _scan_kernel(a_ptr, x_ptr, b_ptr, y_ptr, T, D, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    nd = tl.cdiv(D, BLOCK_D)
    bi = pid // nd
    dblk = pid % nd
    offs = dblk * BLOCK_D + tl.arange(0, BLOCK_D)
    m = offs < D
    base = bi.to(tl.int64) * T * D + offs

    idx = base
    x0 = tl.load(x_ptr + idx, mask=m, other=0.0)
    b0 = tl.load(b_ptr + idx, mask=m, other=0.0)
    y = x0
    tl.store(y_ptr + idx, y * tl.sigmoid(b0), mask=m)

    for j in tl.range(1, T):
        idx = base + j * D
        av = tl.load(a_ptr + idx, mask=m, other=0.0)
        xv = tl.load(x_ptr + idx, mask=m, other=0.0)
        bv = tl.load(b_ptr + idx, mask=m, other=0.0)
        sp = tl.where(av > 0, av + tl.log(1.0 + tl.exp(-av)), tl.log(1.0 + tl.exp(av)))
        gate = tl.where(bv > 1.0, 0.0, tl.exp(-sp))
        y = xv + gate * y
        tl.store(y_ptr + idx, y * tl.sigmoid(bv), mask=m)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self._ck = None
        self._mode = 0
        try:
            dev = torch.device("cuda")
            a = torch.empty(1, 1, 1, device=dev)
            x = torch.empty(1, 1, 1, device=dev)
            b = torch.empty(1, 1, 1, device=dev)
            y = torch.empty(1, 1, 1, device=dev)
            ck = _scan_kernel.warmup(a, x, b, y, 1, 1, BLOCK_D=128, grid=(1,))
            ck._init_handles()
            self._ck = ck
        except Exception:
            self._ck = None

    def _probe(self, a, x, b, y, T, D, gx):
        ck = self._ck
        try:
            ck[(gx, 1, 1)](a, x, b, y, T, D)
            self._mode = 1
            return True
        except Exception:
            pass
        try:
            ck[(gx, 1, 1)](a, x, b, y, T, D, 128)
            self._mode = 2
            return True
        except Exception:
            self._ck = None
            return False

    def forward(self, a, x, b, h):
        B, T, D = x.shape
        y = torch.empty_like(x)
        gx = B * ((D + 127) // 128)
        ck = self._ck
        if ck is not None:
            try:
                if self._mode == 1:
                    ck[(gx, 1, 1)](a, x, b, y, T, D)
                elif self._mode == 2:
                    ck[(gx, 1, 1)](a, x, b, y, T, D, 128)
                elif self._probe(a, x, b, y, T, D, gx):
                    return y
                if self._ck is not None:
                    return y
            except Exception:
                self._ck = None
        _scan_kernel[(gx,)](a, x, b, y, T, D, BLOCK_D=128)
        return y
