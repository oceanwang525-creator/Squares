"""Gen 51 Python Driver: Batched RTX 5090 Equivariant Nematic-Pinned L_p + Defect-Teleport Basin-Hopping."""
from __future__ import annotations
import ctypes as c
import math
import sys
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
for _p in (HERE, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from gpu_runtime import rtc, drv, ptr, size, check
from thermal_guard import gpu_guard

CU_PATH = HERE / 'gpu_equivariant_nematic_lp_5090.cu'
MAX_NBR = 48
LBFGS_M = 5


class GPUEquivariantNematicLpEngine:
    def __init__(self, cu_path: Path = CU_PATH):
        self.cu_path = Path(cu_path)
        self.thermal = gpu_guard
        self.thermal.check()
        self._ws = None
        self._compile()

    def _compile(self):
        src = self.cu_path.read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, b'gpu_equivariant_nematic_lp_5090.cu', 0, None, None) == 0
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
        self.k_dtbh = ptr()
        check(drv.cuModuleGetFunction(c.byref(self.k_dtbh), self.module, b'equivariant_nematic_lp_dtbh'))
        try:
            drv.cuFuncSetCacheConfig(self.k_dtbh, c.c_int(1))
        except Exception:
            pass

    def _ensure_ws(self, B: int, n: int, D: int):
        if self._ws is not None and self._ws['B'] >= B and self._ws['n'] >= n and self._ws['D'] >= D:
            return self._ws
        Bc = max(int(B), 340 if B >= 64 else max(1, int(B)))
        nc = 1024 if B >= 64 else max(32, int(n))
        Dc = max(int(D), 3 * nc + 1)
        BD = Bc * Dc
        BN = Bc * nc
        spec = [
            ('z', BD * 4), ('z_best', BD * 4), ('z_try', BD * 4),
            ('g', BD * 4), ('g_try', BD * 4), ('dir', BD * 4), ('q', BD * 4),
            ('s_hist', LBFGS_M * BD * 4), ('y_hist', LBFGS_M * BD * 4),
            ('nbr', BN * MAX_NBR * 2), ('ncnt', BN * 1),
            ('L_goal', Bc * 4), ('nem_mode', Bc * 4),
            ('th1', Bc * 4), ('th2', Bc * 4), ('param', Bc * 4), ('seed', Bc * 4),
            ('out_pose', BN * 3 * 4), ('out_E', Bc * 4), ('out_ov', Bc * 4), ('out_nbad', Bc * 4),
        ]
        total_bytes = sum(max(64, int(nb)) for _, nb in spec)
        # Enforce thermal & VRAM capacity check BEFORE allocating workspace on GPU!
        self.thermal.check(nbytes=total_bytes)
        if self._ws is not None:
            for p in self._ws['bufs'].values():
                if p.value:
                    drv.cuMemFree_v2(p)
            self._ws = None
        bufs = {}
        try:
            for name, nb in spec:
                p = ptr()
                check(drv.cuMemAlloc_v2(c.byref(p), size(max(64, int(nb)))))
                bufs[name] = p
        except Exception:
            for p in bufs.values():
                if p.value:
                    drv.cuMemFree_v2(p)
            raise
        self._ws = dict(B=Bc, n=nc, D=Dc, bufs=bufs)
        return self._ws

    def run_batch(
        self,
        z_init: np.ndarray,      # (B, D) float32 orbit coords centered in [-H, +H]^2
        n: int,
        sym: int,
        L_goal_arr: np.ndarray,  # (B,)
        nem_mode_arr: np.ndarray,# (B,) int32
        th1_arr: np.ndarray,     # (B,)
        th2_arr: np.ndarray,     # (B,)
        param_arr: np.ndarray,   # (B,)
        n_hops: int = 60,
        skip_melt: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if rng is None:
            rng = np.random.default_rng()
        B, D = z_init.shape
        ws = self._ensure_ws(B, n, D)
        bm = ws['bufs']

        z_h = np.ascontiguousarray(z_init, dtype=np.float32)
        Lg_h = np.ascontiguousarray(L_goal_arr, dtype=np.float32)
        nm_h = np.ascontiguousarray(nem_mode_arr, dtype=np.int32)
        t1_h = np.ascontiguousarray(th1_arr, dtype=np.float32)
        t2_h = np.ascontiguousarray(th2_arr, dtype=np.float32)
        pr_h = np.ascontiguousarray(param_arr, dtype=np.float32)
        sd_h = rng.integers(1, 0x7FFFFFFF, size=B, dtype=np.uint32)

        check(drv.cuMemcpyHtoD_v2(bm['z'], ptr(z_h.ctypes.data), size(z_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bm['L_goal'], ptr(Lg_h.ctypes.data), size(Lg_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bm['nem_mode'], ptr(nm_h.ctypes.data), size(nm_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bm['th1'], ptr(t1_h.ctypes.data), size(t1_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bm['th2'], ptr(t2_h.ctypes.data), size(t2_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bm['param'], ptr(pr_h.ctypes.data), size(pr_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bm['seed'], ptr(sd_h.ctypes.data), size(sd_h.nbytes)))

        a_B = c.c_int(B); a_n = c.c_int(n); a_sym = c.c_int(sym); a_D = c.c_int(D)
        a_nh = c.c_int(n_hops); a_sm = c.c_int(skip_melt)
        args = (
            a_B, a_n, a_sym, a_D,
            bm['z'], bm['z_best'], bm['z_try'], bm['g'], bm['g_try'],
            bm['dir'], bm['q'], bm['s_hist'], bm['y_hist'],
            bm['nbr'], bm['ncnt'],
            bm['L_goal'], bm['nem_mode'], bm['th1'], bm['th2'], bm['param'], bm['seed'],
            a_nh, a_sm,
            bm['out_pose'], bm['out_E'], bm['out_ov'], bm['out_nbad'],
        )
        params = (ptr * len(args))(*(c.addressof(a) for a in args))
        self.thermal.check()
        check(drv.cuLaunchKernel(self.k_dtbh, B, 1, 1, 128, 1, 1, 0, None, params, None))
        check(drv.cuCtxSynchronize())

        out_pose = np.empty((B, n, 3), dtype=np.float32)
        out_E = np.empty(B, dtype=np.float32)
        out_ov = np.empty(B, dtype=np.float32)
        out_nbad = np.empty(B, dtype=np.int32)
        check(drv.cuMemcpyDtoH_v2(ptr(out_pose.ctypes.data), bm['out_pose'], size(out_pose.nbytes)))
        check(drv.cuMemcpyDtoH_v2(ptr(out_E.ctypes.data), bm['out_E'], size(out_E.nbytes)))
        check(drv.cuMemcpyDtoH_v2(ptr(out_ov.ctypes.data), bm['out_ov'], size(out_ov.nbytes)))
        check(drv.cuMemcpyDtoH_v2(ptr(out_nbad.ctypes.data), bm['out_nbad'], size(out_nbad.nbytes)))
        return out_pose.astype(np.float64), out_E.astype(np.float64), out_ov.astype(np.float64), out_nbad
