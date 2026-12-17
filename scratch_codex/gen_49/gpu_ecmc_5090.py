"""Gen 49B Python Driver: Rejection-Free Event-Chain Monte Carlo (ECMC) on RTX 5090."""
from __future__ import annotations
import ctypes as c
import math
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
for _p in (HERE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from gpu_runtime import rtc, drv, ptr, size, check
from thermal_guard import gpu_guard
from family_bricks import half_extent, sat_max_overlap

CU_PATH = HERE / 'gpu_ecmc_5090.cu'


class GPUEcmcEngine:
    def __init__(self, cu_path: Path = CU_PATH):
        self.cu_path = Path(cu_path)
        self.thermal = gpu_guard
        self.thermal.check()
        src = self.cu_path.read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, b'gpu_ecmc_5090.cu', 0, None, None) == 0
        for arch in (b'--gpu-architecture=compute_89', b'--gpu-architecture=compute_86'):
            opts = [arch, b'--std=c++14']
            status = rtc.nvrtcCompileProgram(prog, len(opts), (c.c_char_p * len(opts))(*opts))
            if status == 0:
                break
        sz = size()
        rtc.nvrtcGetProgramLogSize(prog, c.byref(sz))
        log = c.create_string_buffer(sz.value)
        rtc.nvrtcGetProgramLog(prog, log)
        if status != 0:
            raise RuntimeError(f'NVRTC compile failed:\n{log.value.decode(errors="replace")}')
        assert rtc.nvrtcGetPTXSize(prog, c.byref(sz)) == 0
        ptx = c.create_string_buffer(sz.value)
        assert rtc.nvrtcGetPTX(prog, ptx) == 0
        rtc.nvrtcDestroyProgram(c.byref(prog))
        self.module = ptr()
        check(drv.cuModuleLoadData(c.byref(self.module), ptx))
        self.k_ecmc = ptr()
        check(drv.cuModuleGetFunction(c.byref(self.k_ecmc), self.module, b'ecmc_compress_warp'))
        try:
            drv.cuFuncSetCacheConfig(self.k_ecmc, c.c_int(1))
        except Exception:
            pass

    def run_ecmc(
        self,
        seeds: List[np.ndarray],
        B: int,
        L_tgt: float,
        n_cycles: int = 80,
        chains_per_cyc: int = 12,
        chain_len: float = 3.2,
        rng: np.random.Generator = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run B parallel strictly-feasible Rejection-Free ECMC + NPT Compression chains on RTX 5090."""
        if rng is None:
            rng = np.random.default_rng()
        n = len(seeds[0])
        pos_h = np.zeros((B, n, 3), dtype=np.float32)
        L_h = np.zeros(B, dtype=np.float32)
        L_tgt_h = np.full(B, float(L_tgt), dtype=np.float32)
        th_h = np.zeros(B, dtype=np.float32)
        P_h = np.zeros(B, dtype=np.float32)
        ang_bank = [math.atan(0.5), math.atan(1/3), math.atan(2/5), math.atan(3/7), math.radians(23.5), math.radians(43.6)]

        # Pre-normalize & ensure strict zero-overlap expansion for every input seed!
        clean_seeds = []
        for arr in seeds:
            q = np.asarray(arr, dtype=np.float64).copy()
            h = half_extent(q[:, 2])
            cx = 0.5 * (float((q[:, 0] - h).min()) + float((q[:, 0] + h).max()))
            cy = 0.5 * (float((q[:, 1] - h).min()) + float((q[:, 1] + h).max()))
            q[:, 0] -= cx; q[:, 1] -= cy
            ov = float(sat_max_overlap(q))
            if ov > -1e-6:
                sc = (1.0 + 1e-4) / max(0.5, 1.0 - max(0.0, ov))
                q[:, :2] *= sc
            h2 = half_extent(q[:, 2])
            L0 = max(float((q[:, 0] + h2).max() - (q[:, 0] - h2).min()),
                     float((q[:, 1] + h2).max() - (q[:, 1] - h2).min())) + 1e-4
            clean_seeds.append((q, L0))

        for b in range(B):
            q, L0 = clean_seeds[b % len(clean_seeds)]
            # Expand slightly so ECMC has room to breathe & reorder dislocations!
            breathe = 1.0 + (0.001 + 0.018 * ((b % 8) / 7.0))
            qb = q.copy()
            qb[:, :2] *= breathe
            pos_h[b] = qb.astype(np.float32)
            L_h[b] = float(L0 * breathe + 0.002)
            th_h[b] = float(ang_bank[b % len(ang_bank)]) * (1.0 if (b // len(ang_bank)) % 2 == 0 else -1.0)
            P_h[b] = float(np.geomspace(12.0, 220.0, 8)[b % 8])

        seeds_h = rng.integers(1, 0x7FFFFFFF, size=B, dtype=np.uint32)

        arrays = (pos_h, L_h, L_tgt_h, th_h, P_h, seeds_h)
        total_bytes = sum(max(64, int(a.nbytes)) for a in arrays)
        # Enforce VRAM capacity & temperature check BEFORE any GPU allocation!
        self.thermal.check(nbytes=total_bytes)

        alloced = []
        def alloc_up(a: np.ndarray) -> ptr:
            ac = np.ascontiguousarray(a)
            p = ptr()
            check(drv.cuMemAlloc_v2(c.byref(p), size(max(64, ac.nbytes))))
            alloced.append(p)
            check(drv.cuMemcpyHtoD_v2(p, ptr(ac.ctypes.data), size(ac.nbytes)))
            return p

        try:
            d_pos = alloc_up(pos_h); d_L = alloc_up(L_h); d_Lt = alloc_up(L_tgt_h)
            d_th = alloc_up(th_h); d_P = alloc_up(P_h); d_sd = alloc_up(seeds_h)
            a_B = c.c_int(B); a_n = c.c_int(n)
            a_nc = c.c_int(n_cycles); a_ch = c.c_int(chains_per_cyc); a_cl = c.c_float(chain_len)
            args = (a_B, a_n, d_pos, d_L, d_Lt, d_th, d_P, d_sd, a_nc, a_ch, a_cl)
            params = (ptr * len(args))(*(c.addressof(x) for x in args))
            self.thermal.check()
            check(drv.cuLaunchKernel(self.k_ecmc, B, 1, 1, 32, 1, 1, 0, None, params, None))
            check(drv.cuCtxSynchronize())
            check(drv.cuMemcpyDtoH_v2(ptr(pos_h.ctypes.data), d_pos, size(pos_h.nbytes)))
            check(drv.cuMemcpyDtoH_v2(ptr(L_h.ctypes.data), d_L, size(L_h.nbytes)))
        finally:
            for p in alloced:
                if p.value:
                    drv.cuMemFree_v2(p)
        return pos_h.astype(np.float64), L_h.astype(np.float64)
