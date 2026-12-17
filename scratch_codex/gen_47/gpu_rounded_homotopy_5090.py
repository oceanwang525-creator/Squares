"""Gen 47 Rounded-Square Homotopy (r: 0.16 -> 0.08 -> 0.03 -> 0.006 -> 0.0) RTX 5090 Driver."""
from __future__ import annotations
import ctypes as c
import math
import sys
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

CU_PATH = HERE / 'gpu_rounded_homotopy_5090.cu'
MAX_NBR = 28
H_LBFGS_M = 6


class GPURoundedHomotopyEngine:
    def __init__(self, cu_path: Path = CU_PATH):
        self.cu_path = Path(cu_path)
        self.thermal = gpu_guard
        self.thermal.check()
        self._ws = None
        self._compile()

    def _compile(self):
        src = self.cu_path.read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, b'gpu_rounded_homotopy_5090.cu', 0, None, None) == 0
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
        self.k_hom = ptr()
        check(drv.cuModuleGetFunction(c.byref(self.k_hom), self.module, b'rounded_homotopy_lbfgs_f32'))

    def _ensure_ws(self, B: int, n: int):
        if self._ws is not None and self._ws['B'] >= B and self._ws['n'] >= n:
            return self._ws
        if self._ws is not None:
            for k, p in self._ws['bufs'].items():
                if p.value:
                    drv.cuMemFree_v2(p)
        Bc = max(B, 512)
        nc = max(n, 1024)
        Dc = 3 * nc + 3
        def alloc(nb: int) -> ptr:
            p = ptr()
            check(drv.cuMemAlloc_v2(c.byref(p), size(max(64, nb))))
            return p
        BD = Bc * Dc
        BN = Bc * nc
        self._ws = dict(
            B=Bc, n=nc,
            bufs=dict(
                z=alloc(BD * 4), z_try=alloc(BD * 4), g=alloc(BD * 4), g_try=alloc(BD * 4),
                dir=alloc(BD * 4), q=alloc(BD * 4),
                s_hist=alloc(H_LBFGS_M * BD * 4), y_hist=alloc(H_LBFGS_M * BD * 4),
                nbr=alloc(BN * MAX_NBR * 2), ncnt=alloc(BN * 1),
                r_st=alloc(64), pw_st=alloc(64), nw_st=alloc(64),
                th=alloc(Bc * 4), nm=alloc(Bc * 4), out_L=alloc(Bc * 4),
            ),
        )
        return self._ws

    def run_homotopy(
        self,
        pos_list: List[np.ndarray],
        L_init: np.ndarray,
        th_arr: np.ndarray,
        nm_arr: np.ndarray,
        r_stages: Tuple[float, ...] = (0.17, 0.11, 0.055, 0.020, 0.004),
        pw_stages: Tuple[float, ...] = (45.0, 140.0, 450.0, 1600.0, 6000.0),
        nw_stages: Tuple[float, ...] = (0.18, 0.10, 0.04, 0.0, 0.0),
        steps_per_stage: int = 110,
        L_weight: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B = len(pos_list)
        n = len(pos_list[0])
        D = 3 * n + 3
        ws = self._ensure_ws(B, n)
        bmap = ws['bufs']

        z_h = np.zeros((B, D), dtype=np.float32)
        for b, arr in enumerate(pos_list):
            q = np.asarray(arr, dtype=np.float64)
            h = half_extent(q[:, 2])
            cx = 0.5 * (float((q[:, 0] - h).min()) + float((q[:, 0] + h).max()))
            cy = 0.5 * (float((q[:, 1] - h).min()) + float((q[:, 1] + h).max()))
            z_h[b, :n] = q[:, 0] - cx
            z_h[b, n:2 * n] = q[:, 1] - cy
            z_h[b, 2 * n:3 * n] = q[:, 2]
            z_h[b, 3 * n] = 0.0
            z_h[b, 3 * n + 1] = 0.0
            z_h[b, 3 * n + 2] = float(L_init[b])

        r_h = np.asarray(r_stages, dtype=np.float32)
        pw_h = np.asarray(pw_stages, dtype=np.float32)
        nw_h = np.asarray(nw_stages, dtype=np.float32)
        th_h = np.ascontiguousarray(th_arr, dtype=np.float32)
        nm_h = np.ascontiguousarray(nm_arr, dtype=np.int32)

        check(drv.cuMemcpyHtoD_v2(bmap['z'], ptr(z_h.ctypes.data), size(z_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bmap['r_st'], ptr(r_h.ctypes.data), size(r_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bmap['pw_st'], ptr(pw_h.ctypes.data), size(pw_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bmap['nw_st'], ptr(nw_h.ctypes.data), size(nw_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bmap['th'], ptr(th_h.ctypes.data), size(th_h.nbytes)))
        check(drv.cuMemcpyHtoD_v2(bmap['nm'], ptr(nm_h.ctypes.data), size(nm_h.nbytes)))

        threads = min(1024, max(32, ((n + 31) // 32) * 32))
        a_B = c.c_int(B); a_n = c.c_int(n); a_D = c.c_int(D)
        a_ns = c.c_int(len(r_stages)); a_sps = c.c_int(steps_per_stage); a_Lw = c.c_float(L_weight)
        args = (
            a_B, a_n, a_D,
            bmap['z'], bmap['z_try'], bmap['g'], bmap['g_try'],
            bmap['dir'], bmap['q'], bmap['s_hist'], bmap['y_hist'],
            bmap['nbr'], bmap['ncnt'],
            bmap['r_st'], bmap['pw_st'], bmap['nw_st'],
            bmap['th'], bmap['nm'], a_ns, a_sps, a_Lw, bmap['out_L'],
        )
        params = (ptr * len(args))(*(c.addressof(a) for a in args))
        self.thermal.check()
        check(drv.cuLaunchKernel(self.k_hom, B, 1, 1, threads, 1, 1, 0, None, params, None))
        check(drv.cuCtxSynchronize())

        out_z = np.empty((B, D), dtype=np.float32)
        out_L = np.empty(B, dtype=np.float32)
        check(drv.cuMemcpyDtoH_v2(ptr(out_z.ctypes.data), bmap['z'], size(out_z.nbytes)))
        check(drv.cuMemcpyDtoH_v2(ptr(out_L.ctypes.data), bmap['out_L'], size(out_L.nbytes)))

        poses = np.empty((B, n, 3), dtype=np.float64)
        for b in range(B):
            ox = float(out_z[b, 3 * n]); oy = float(out_z[b, 3 * n + 1])
            poses[b, :, 0] = out_z[b, :n].astype(np.float64) - ox
            poses[b, :, 1] = out_z[b, n:2 * n].astype(np.float64) - oy
            poses[b, :, 2] = out_z[b, 2 * n:3 * n].astype(np.float64)
        return poses, out_L.astype(np.float64)

    def close(self):
        if self._ws is not None:
            for p in self._ws['bufs'].values():
                if p.value:
                    drv.cuMemFree_v2(p)
            self._ws = None
