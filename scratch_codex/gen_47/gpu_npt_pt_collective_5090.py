"""Gen 47 P2: 4-Warp Isobaric NPT Parallel Tempering + Collective Moves Driver (RTX 5090).

Couples directly with `GPUAlmLbfgsEngine` (Gen 47 P1) so every periodic quench runs
100% on RTX 5090 (zero CPU bottleneck until a true `< L_inc + 2e-4` candidate emerges!).
"""
from __future__ import annotations
import ctypes as c
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
for _p in (HERE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from gpu_runtime import rtc, drv, ptr, size, check
from thermal_guard import gpu_guard
from family_bricks import half_extent

CU_PATH = HERE / 'gpu_npt_pt_collective_5090.cu'


def _center_box(arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
    q = np.asarray(arr, dtype=np.float64).copy()
    h = half_extent(q[:, 2])
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    q[:, 2] = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    return q, xmax - xmin, ymax - ymin


class GPUNptPtEngine:
    def __init__(self, cu_path: Path = CU_PATH):
        self.cu_path = Path(cu_path)
        self.thermal = gpu_guard
        self.thermal.check()
        self._compile()

    def _compile(self):
        src = self.cu_path.read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, b'gpu_npt_pt_collective_5090.cu', 0, None, None) == 0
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
        self.k_step = ptr()
        self.k_ex = ptr()
        check(drv.cuModuleGetFunction(c.byref(self.k_step), self.module, b'npt_pt_collective_step'))
        check(drv.cuModuleGetFunction(c.byref(self.k_ex), self.module, b'pt_exchange_ladders'))
        try:
            drv.cuFuncSetCacheConfig(self.k_step, c.c_int(1))
        except Exception:
            pass

    def run_ladders(
        self,
        seeds: List[np.ndarray],
        L_ref: float,
        L_inc: float,
        n_ladders: int = 32,
        rung_cnt: int = 16,
        n_exchanges: int = 80,
        sweeps_per_ex: int = 1800,
        ang_grid_rad: Optional[List[float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run `n_ladders x rung_cnt` collective-move isobaric NPT-PT replicas on RTX 5090.

        Returns:
          best_poses: (B, n, 3) float64 — lowest penalized (L + 25*sqrt(E)) snapshot per replica
          final_poses: (B, n, 3) float64 — end-of-run poses
          best_scores: (B,) float64
          swap_rates: (rung_cnt - 1,) float64 — replica exchange acceptance rates across rungs
        """
        if rng is None:
            rng = np.random.default_rng()
        B = n_ladders * rung_cnt
        n = len(seeds[0])
        if ang_grid_rad is None:
            ang_grid_rad = [math.radians(a) for a in (16.5, 18.435, 20.5, 21.801, 23.2, 26.565, 31.0, 45.0)]

        # Exact statistical-mechanics NPT ladder:
        # Heat capacity C_v ~ 1.5*n -> adjacent T ratio r_T = 1 + 1.45/sqrt(n) keeps swap_rate ~ 30%-45%
        # at ALL n = 50..1000! And beta_r * P_r smoothly brackets entropic wall pressure 2*sqrt(n).
        p_ent = 2.0 * math.sqrt(float(n))
        r_T = 1.0 + 1.45 / math.sqrt(float(n))
        # Center the melting window around T_mid ~ 1.2e-3 so cold rungs crystallize & hot rungs flow!
        T_min = max(1.5e-6, 4.0e-3 / (r_T ** (rung_cnt - 1)))
        rung_T = (T_min * (r_T ** np.arange(rung_cnt))).astype(np.float32)
        alpha_r = np.geomspace(12.0 * p_ent, 1.5 * p_ent, rung_cnt)
        rung_P = (alpha_r * rung_T).astype(np.float32)
        rung_nw = np.zeros(rung_cnt, dtype=np.float32)
        for r in range(rung_cnt // 4, (3 * rung_cnt) // 4):
            u = (r - rung_cnt // 4) / max(1.0, (rung_cnt // 2) - 1.0)
            rung_nw[r] = float(0.0020 * math.sin(math.pi * u))

        pos_h = np.zeros((B, n, 3), dtype=np.float32)
        Lxy_h = np.zeros((B, 2), dtype=np.float32)
        T_h = np.zeros(B, dtype=np.float32)
        P_h = np.zeros(B, dtype=np.float32)
        nw_h = np.zeros(B, dtype=np.float32)
        th_h = np.zeros(B, dtype=np.float32)
        nm_h = np.zeros(B, dtype=np.int32)
        sxy_h = np.zeros(B, dtype=np.float32)
        sa_h = np.zeros(B, dtype=np.float32)
        slot_h = np.zeros((n_ladders, rung_cnt), dtype=np.int32)

        for lad in range(n_ladders):
            th_lad = float(ang_grid_rad[lad % len(ang_grid_rad)])
            # Mix single-sign (mode 1), dual-sign (mode 2), and pure unbiased (mode 0) ladders!
            nm_lad = 0 if (lad % 4 == 0) else (1 if (lad % 4 == 1) else 2)
            base_q, W0, H0 = _center_box(seeds[lad % len(seeds)])
            L0 = max(W0, H0)
            for r in range(rung_cnt):
                b = lad * rung_cnt + r
                slot_h[lad, r] = b
                # Start hotter rungs slightly expanded so they immediately flow!
                expand = 1.0 + (0.018 * (r / max(1, rung_cnt - 1)))
                q_r = base_q.copy()
                q_r[:, :2] *= expand
                if r >= 10:
                    q_r[:, :2] += rng.normal(0.0, 0.06, (n, 2))
                    q_r[:, 2] += rng.normal(0.0, 0.12, n)
                pos_h[b] = q_r.astype(np.float32)
                L_b = max(L_ref - 0.005, L0 * expand)
                Lxy_h[b, 0] = L_b
                Lxy_h[b, 1] = L_b
                T_h[b] = rung_T[r]
                P_h[b] = rung_P[r]
                nw_h[b] = rung_nw[r]
                th_h[b] = th_lad
                nm_h[b] = nm_lad
                sxy_h[b] = float(0.004 + 0.14 * (r / max(1, rung_cnt - 1)) ** 1.6)
                sa_h[b] = float(0.008 + 0.22 * (r / max(1, rung_cnt - 1)) ** 1.4)

        best_pos_h = pos_h.copy()
        best_L_h = np.full(B, 1e9, dtype=np.float32)
        E_h = np.zeros(B, dtype=np.float32)
        Enem_h = np.zeros(B, dtype=np.float32)
        rng_h = rng.integers(1, 0x7FFFFFFF, size=B, dtype=np.uint32)
        ex_rng_h = rng.integers(1, 0x7FFFFFFF, size=n_ladders, dtype=np.uint32)
        swap_h = np.zeros(rung_cnt - 1, dtype=np.int32)

        def d_alloc_copy(arr: np.ndarray) -> ptr:
            arr_c = np.ascontiguousarray(arr)
            p = ptr()
            check(drv.cuMemAlloc_v2(c.byref(p), size(max(64, arr_c.nbytes))))
            check(drv.cuMemcpyHtoD_v2(p, ptr(arr_c.ctypes.data), size(arr_c.nbytes)))
            return p

        d_pos = d_alloc_copy(pos_h)
        d_Lxy = d_alloc_copy(Lxy_h)
        d_E = d_alloc_copy(E_h)
        d_Enem = d_alloc_copy(Enem_h)
        d_bpos = d_alloc_copy(best_pos_h)
        d_bL = d_alloc_copy(best_L_h)
        d_T = d_alloc_copy(T_h)
        d_P = d_alloc_copy(P_h)
        d_nw = d_alloc_copy(nw_h)
        d_th = d_alloc_copy(th_h)
        d_nm = d_alloc_copy(nm_h)
        d_sxy = d_alloc_copy(sxy_h)
        d_sa = d_alloc_copy(sa_h)
        d_rng = d_alloc_copy(rng_h)
        d_slot = d_alloc_copy(slot_h)
        d_rT = d_alloc_copy(rung_T)
        d_rP = d_alloc_copy(rung_P)
        d_rnw = d_alloc_copy(rung_nw)
        d_erng = d_alloc_copy(ex_rng_h)
        d_swap = d_alloc_copy(swap_h)

        try:
            a_B = c.c_int(B)
            a_n = c.c_int(n)
            a_kar = c.c_float(0.6)
            a_Lmin = c.c_float(max(math.sqrt(n), L_ref - 0.04))
            a_Lmax = c.c_float(L_inc + 0.55)
            a_sw = c.c_int(sweeps_per_ex)
            a_nlad = c.c_int(n_ladders)
            a_rcnt = c.c_int(rung_cnt)

            step_args = (
                a_B, a_n, d_pos, d_Lxy, d_E, d_Enem, d_bpos, d_bL,
                d_T, d_P, d_nw, d_th, d_nm, d_sxy, d_sa, d_rng,
                a_kar, a_Lmin, a_Lmax, a_sw,
            )
            step_params = (ptr * len(step_args))(*(c.addressof(x) for x in step_args))

            for ex in range(n_exchanges):
                if (ex & 7) == 0:
                    self.thermal.check()
                check(drv.cuLaunchKernel(self.k_step, B, 1, 1, 128, 1, 1, 0, None, step_params, None))
                a_par = c.c_int(ex & 1)
                ex_args = (
                    a_nlad, a_rcnt, a_par, d_slot, d_E, d_Enem, d_Lxy,
                    d_T, d_P, d_nw, d_rT, d_rP, d_rnw, d_erng, d_swap,
                )
                ex_params = (ptr * len(ex_args))(*(c.addressof(x) for x in ex_args))
                check(drv.cuLaunchKernel(self.k_ex, (n_ladders + 31) // 32, 1, 1, 32, 1, 1, 0, None, ex_params, None))
            check(drv.cuCtxSynchronize())

            check(drv.cuMemcpyDtoH_v2(ptr(best_pos_h.ctypes.data), d_bpos, size(best_pos_h.nbytes)))
            check(drv.cuMemcpyDtoH_v2(ptr(pos_h.ctypes.data), d_pos, size(pos_h.nbytes)))
            check(drv.cuMemcpyDtoH_v2(ptr(best_L_h.ctypes.data), d_bL, size(best_L_h.nbytes)))
            check(drv.cuMemcpyDtoH_v2(ptr(swap_h.ctypes.data), d_swap, size(swap_h.nbytes)))
        finally:
            for p in (d_pos, d_Lxy, d_E, d_Enem, d_bpos, d_bL, d_T, d_P, d_nw, d_th, d_nm,
                      d_sxy, d_sa, d_rng, d_slot, d_rT, d_rP, d_rnw, d_erng, d_swap):
                drv.cuMemFree_v2(p)

        # Swap attempts per rung = n_ladders * (n_exchanges / 2)
        att = max(1.0, n_ladders * 0.5 * n_exchanges)
        return best_pos_h.astype(np.float64), pos_h.astype(np.float64), best_L_h.astype(np.float64), swap_h.astype(np.float64) / att
