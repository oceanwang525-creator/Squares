"""Gen 47 P1: Batched RTX 5090 Kink-Free 4-Corner PHR Augmented Lagrangian L-BFGS (FP32 + FP64).

Compiles `gpu_alm_lbfgs_5090.cu` via NVRTC (compute_89, strict IEEE, no --use_fast_math)
with persistent VRAM buffer caching across batches (zero per-call cuMemAlloc/cuMemFree).

Usage:
    eng = GPUAlmLbfgsEngine()
    q_out, L_out, viol_out = eng.polish_two_stage(pos_list, L_init=None)
"""
from __future__ import annotations
import ctypes as c
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
for _p in (HERE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from gpu_runtime import rtc, drv, ptr, size, check, upload, download
from thermal_guard import gpu_guard
from family_bricks import half_extent, sat_max_overlap

CU_PATH = HERE / 'gpu_alm_lbfgs_5090.cu'
MAX_DEG = 24
LBFGS_M = 8


_SM_COUNT: Optional[int] = None


def sm_count() -> int:
    """Streaming-multiprocessor count of the current CUDA device (0 if unknown).

    Only a positive answer is cached: a query made before the CUDA context exists fails, and caching
    that 0 used to lock every later default_top_f64() into the full-batch fallback for the session.
    """
    global _SM_COUNT
    if _SM_COUNT:
        return _SM_COUNT
    try:
        dev = c.c_int()
        check(drv.cuCtxGetDevice(c.byref(dev)))
        val = c.c_int()
        check(drv.cuDeviceGetAttribute(c.byref(val), 16, dev))  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        sms = int(val.value)
    except Exception:
        return 0
    if sms > 0:
        _SM_COUNT = sms
    return max(0, sms)


def default_top_f64(batch: int = 170) -> int:
    """FP64 survivors for `polish_two_stage`: one block per SM, i.e. a single kernel wave.

    The FP64 ALM kernel is latency-bound per block, so FP64 time is set by the number of waves:
    on an RTX 5090 (170 SMs) the whole B=170 batch is one wave, but on a 66-SM card it is three.
    Override with SQUARES_ALM_TOP_F64 (e.g. 170 restores full-batch FP64 everywhere).
    """
    env = os.environ.get('SQUARES_ALM_TOP_F64', '').strip()
    if env.isdigit() and int(env) > 0:
        return min(int(batch), int(env))
    sms = sm_count()
    if sms <= 0:
        return int(batch)
    return max(32, min(int(batch), sms))


def _center_and_L(arr: np.ndarray) -> Tuple[np.ndarray, float]:
    q = np.asarray(arr, dtype=np.float64).copy()
    h = half_extent(q[:, 2])
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    q[:, 2] = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    return q, max(xmax - xmin, ymax - ymin)


class _Workspace:
    """Persistent VRAM buffers for (dtype, B_cap, n_cap) to avoid per-call alloc churn."""
    @staticmethod
    def estimate_bytes(is_f64: bool, B_cap: int, n_cap: int) -> int:
        D_cap = 3 * n_cap + 3
        E_cap = 7 * n_cap
        elem = 8 if is_f64 else 4
        BD = B_cap * D_cap
        BE = B_cap * E_cap
        BN = B_cap * n_cap
        sizes = (
            6 * BD * elem,
            2 * LBFGS_M * BD * elem,
            2 * BE * 4,
            2 * BE * 1,
            2 * BE * 4 * elem,
            BN * 16 * elem,
            BN * MAX_DEG * 4,
            BN * 1,
            2 * B_cap * elem,
        )
        return sum(max(64, int(s)) for s in sizes)

    def __init__(self, is_f64: bool, B_cap: int, n_cap: int):
        self.is_f64 = is_f64
        self.B_cap = B_cap
        self.n_cap = n_cap
        self.D_cap = 3 * n_cap + 3
        self.E_cap = 7 * n_cap
        elem = 8 if is_f64 else 4
        BD = B_cap * self.D_cap
        BE = B_cap * self.E_cap
        BN = B_cap * n_cap
        spec = [
            ('z', BD * elem), ('z_try', BD * elem), ('g', BD * elem), ('g_try', BD * elem),
            ('dir', BD * elem), ('q', BD * elem),
            ('s_hist', LBFGS_M * BD * elem), ('y_hist', LBFGS_M * BD * elem),
            ('edge_ij', BE * 4), ('edge_meta', BE * 1), ('edge_lam', BE * 4 * elem),
            ('prev_ij', BE * 4), ('prev_meta', BE * 1), ('prev_lam', BE * 4 * elem),
            ('wall_lam', BN * 16 * elem), ('adj_edge', BN * MAX_DEG * 4), ('adj_cnt', BN * 1),
            ('out_L', B_cap * elem), ('out_viol', B_cap * elem),
        ]
        self.bufs = {}
        try:
            for name, nb in spec:
                p = ptr()
                check(drv.cuMemAlloc_v2(c.byref(p), size(max(64, int(nb)))))
                self.bufs[name] = p
        except Exception:
            self.free()
            raise

    def free(self):
        for p in self.bufs.values():
            if p.value:
                drv.cuMemFree_v2(p)
        self.bufs.clear()


class GPUAlmLbfgsEngine:
    def __init__(self, cu_path: Path = CU_PATH):
        self.cu_path = Path(cu_path)
        self.thermal = gpu_guard
        self.thermal.check()
        self._ws_cache: Dict[bool, _Workspace] = {}
        self.last_f64_rows: Optional[np.ndarray] = None
        self._compile()

    def _compile(self):
        src = self.cu_path.read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, b'gpu_alm_lbfgs_5090.cu', 0, None, None) == 0
        # Try compute_89 first, fallback to compute_86 if older NVRTC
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
        self.k_f32 = ptr()
        self.k_f64 = ptr()
        check(drv.cuModuleGetFunction(c.byref(self.k_f32), self.module, b'alm_lbfgs_f32'))
        check(drv.cuModuleGetFunction(c.byref(self.k_f64), self.module, b'alm_lbfgs_f64'))

    def _get_ws(self, is_f64: bool, B: int, n: int) -> _Workspace:
        ws = self._ws_cache.get(is_f64)
        if ws is None or ws.B_cap < B or ws.n_cap < n:
            B_cap = max(int(B), 176 if B >= 32 else max(1, int(B)))
            n_cap = 1024 if B >= 32 else max(32, int(n))
            est = _Workspace.estimate_bytes(is_f64, B_cap, n_cap)
            # Enforce VRAM capacity & temperature check BEFORE allocating GPU workspace!
            self.thermal.check(nbytes=est)
            if ws is not None:
                ws.free()
                self._ws_cache.pop(is_f64, None)
            ws = _Workspace(is_f64, B_cap, n_cap)
            self._ws_cache[is_f64] = ws
        return ws

    def _run_kernel(
        self,
        pos_list: List[np.ndarray],
        is_f64: bool,
        L_init: Optional[np.ndarray],
        rho0: float,
        rho_mult: float,
        rho_max: float,
        outer_iters: int,
        inner_iters: int,
        L_weight: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        B = len(pos_list)
        if B == 0:
            return np.zeros((0, 0, 3)), np.zeros(0), np.zeros(0)
        n = len(pos_list[0])
        assert 1 <= n <= 1024, f'Unsupported n={n}'
        D = 3 * n + 3
        E_max = 7 * n
        dtype = np.float64 if is_f64 else np.float32
        ctype = c.c_double if is_f64 else c.c_float

        z_host = np.zeros((B, D), dtype=dtype)
        for b, arr in enumerate(pos_list):
            q, L0 = _center_and_L(arr)
            if L_init is not None:
                L0 = float(L_init[b])
            z_host[b, :n] = q[:, 0]
            z_host[b, n:2 * n] = q[:, 1]
            z_host[b, 2 * n:3 * n] = q[:, 2]
            z_host[b, 3 * n] = 0.0
            z_host[b, 3 * n + 1] = 0.0
            z_host[b, 3 * n + 2] = L0
        z_host = np.ascontiguousarray(z_host)

        ws = self._get_ws(is_f64, B, n)
        bmap = ws.bufs
        check(drv.cuMemcpyHtoD_v2(bmap['z'], ptr(z_host.ctypes.data), size(z_host.nbytes)))

        threads = min(256, max(32, ((n + 31) // 32) * 32))
        a_B = c.c_int(B)
        a_n = c.c_int(n)
        a_D = c.c_int(D)
        a_E = c.c_int(E_max)
        a_rho0 = ctype(rho0)
        a_rmul = ctype(rho_mult)
        a_rmax = ctype(rho_max)
        a_out = c.c_int(outer_iters)
        a_inn = c.c_int(inner_iters)
        a_Lw = ctype(L_weight)
        a_warm = c.c_int(0)

        args = (
            a_B, a_n, a_D, a_E,
            bmap['z'], bmap['z_try'], bmap['g'], bmap['g_try'],
            bmap['dir'], bmap['q'], bmap['s_hist'], bmap['y_hist'],
            bmap['edge_ij'], bmap['edge_meta'], bmap['edge_lam'],
            bmap['prev_ij'], bmap['prev_meta'], bmap['prev_lam'],
            bmap['wall_lam'], bmap['adj_edge'], bmap['adj_cnt'],
            a_rho0, a_rmul, a_rmax, a_out, a_inn, a_Lw,
            bmap['out_L'], bmap['out_viol'], a_warm,
        )
        params = (ptr * len(args))(*(c.addressof(a) for a in args))
        self.thermal.check()
        kern = self.k_f64 if is_f64 else self.k_f32
        check(drv.cuLaunchKernel(kern, B, 1, 1, threads, 1, 1, 0, None, params, None))
        check(drv.cuCtxSynchronize())

        out_z = np.empty((B, D), dtype=dtype)
        out_L = np.empty(B, dtype=dtype)
        out_v = np.empty(B, dtype=dtype)
        check(drv.cuMemcpyDtoH_v2(ptr(out_z.ctypes.data), bmap['z'], size(out_z.nbytes)))
        check(drv.cuMemcpyDtoH_v2(ptr(out_L.ctypes.data), bmap['out_L'], size(out_L.nbytes)))
        check(drv.cuMemcpyDtoH_v2(ptr(out_v.ctypes.data), bmap['out_viol'], size(out_v.nbytes)))

        poses = np.empty((B, n, 3), dtype=np.float64)
        for b in range(B):
            ox = float(out_z[b, 3 * n])
            oy = float(out_z[b, 3 * n + 1])
            poses[b, :, 0] = out_z[b, :n].astype(np.float64) - ox
            poses[b, :, 1] = out_z[b, n:2 * n].astype(np.float64) - oy
            poses[b, :, 2] = out_z[b, 2 * n:3 * n].astype(np.float64)
        return poses, out_L.astype(np.float64), out_v.astype(np.float64)

    def polish_batch_f32(
        self,
        pos_list: List[np.ndarray],
        L_init: Optional[np.ndarray] = None,
        rho0: float = 200.0,
        rho_mult: float = 4.0,
        rho_max: float = 2e6,
        outer_iters: int = 6,
        inner_iters: int = 50,
        L_weight: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._run_kernel(pos_list, False, L_init, rho0, rho_mult, rho_max, outer_iters, inner_iters, L_weight)

    def polish_batch_f64(
        self,
        pos_list: List[np.ndarray],
        L_init: Optional[np.ndarray] = None,
        rho0: float = 1000.0,
        rho_mult: float = 5.0,
        rho_max: float = 5e8,
        outer_iters: int = 12,
        inner_iters: int = 65,
        L_weight: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._run_kernel(pos_list, True, L_init, rho0, rho_mult, rho_max, outer_iters, inner_iters, L_weight)

    def polish_two_stage(
        self,
        pos_list: List[np.ndarray],
        L_init: Optional[np.ndarray] = None,
        top_f64: int = 170,
        pin: Tuple[int, ...] = (),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast FP32 screen across full batch -> exact FP64 ALM-LBFGS on top_f64 survivors.

        `pin` lists batch indices that always join the FP64 stage (e.g. the incumbent at 0), whatever
        their FP32 rank. Rows outside the FP64 set keep their FP32 result.
        After the call `self.last_f64_rows` holds the batch indices that went through FP64 (sorted),
        so callers can rank and exact-check only FP64-polished rows.
        """
        p1, L1, v1 = self.polish_batch_f32(pos_list, L_init=L_init)
        # Rank by feasible-adjusted side length L1 + 20 * max(0, v1). The FP32 stage is deliberately
        # lenient on violation (FP64 still has to clean it up); the final screen uses its own weight.
        score = L1 + 20.0 * np.maximum(0.0, v1)
        B = len(pos_list)
        if B <= top_f64:
            p2, L2, v2 = self.polish_batch_f64([p1[b] for b in range(B)], L_init=L1)
            self.last_f64_rows = np.arange(B, dtype=np.int64)
            return p2, L2, v2
        if pin:
            pinned = list(dict.fromkeys(int(i) for i in pin if 0 <= int(i) < B))
            rest = [int(b) for b in np.argsort(score) if int(b) not in pinned]
            idx = np.asarray(pinned + rest[:max(0, top_f64 - len(pinned))], dtype=np.int64)
        else:
            idx = np.argsort(score)[:top_f64]
        p2, L2, v2 = self.polish_batch_f64([p1[b] for b in idx], L_init=L1[idx])
        self.last_f64_rows = np.sort(np.asarray(idx, dtype=np.int64))
        p_out = p1.copy()
        L_out = L1.copy()
        v_out = v1.copy()
        for k, b in enumerate(idx):
            p_out[b] = p2[k]
            L_out[b] = L2[k]
            v_out[b] = v2[k]
        return p_out, L_out, v_out

    def close(self):
        for ws in self._ws_cache.values():
            ws.free()
        self._ws_cache.clear()
