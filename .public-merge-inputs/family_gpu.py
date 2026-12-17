"""GPU-Native Rectangular Brick Factory & Masked-Seam Multi-Family Compressor.

Drives `family_gpu_kernels.cu` on NVIDIA RTX 4070 Ti SUPER (sm_86/sm_89) via NVRTC:
  1. `relax_sa_rect_warp`: B=256..512 single-wave Rectangular-Box Masked-Seam Nematic Warp-SA
  2. `relax_fire_f32_rect_crush`: Verlet-skin FP32 Rectangular Aniso-Shear Crush + Freeze Mask
  3. `relax_fire_f64_rect_varF`: Exact IEEE FP64 Joint (x, y, theta, f) minimizing max(W-w, H-h)

Provides:
  - `FamilyGPUEngine.synthesize_brick_gpu(...)`: Discovers brand-new Pareto bricks (w, h, g)
    directly on GPU from scratch (nematic rational liquid crystals + parametric Mohsen Karimi
    tilted bands + period-spliced/peeled donor mutations + crossover)!
  - `FamilyGPUEngine.melt_and_compress_batch(...)`: Takes 16..128 assembled global multi-brick
    or parametric family candidates (with per-candidate seam melt_masks) -> GPU Masked-Seam
    Warp-SA -> Full-Box Release -> Verlet-FP32 Aniso-Shear Crush -> Two-Stage Exact FP64 varL!
"""
from __future__ import annotations

import ctypes as c
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
for _p in (DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from gpu_runtime import rtc, drv, ptr, size, check, upload, download
from gpu_engine import ThermalGuard, normalize_pose
from thermal_guard import gpu_guard
from family_bricks import rect_bbox, half_extent, sat_max_overlap, sat_total_penalty, make_brick, d4_brick

CU_PATH = DATA / 'family_gpu_kernels.cu'

RATIONAL_ANGLES = [
    math.atan2(1.0, 2.0),   # 26.565 deg (n=234, 491, 261, 367 WR crushers!)
    math.atan2(1.0, 3.0),   # 18.435 deg (n=273, 209 WR crushers!)
    math.atan2(2.0, 5.0),   # 21.801 deg (n=530, 577, 810, 913!)
    math.atan2(3.0, 7.0),   # 23.199 deg (n=985, 805!)
    math.atan2(1.0, 4.0),   # 14.036 deg (high-S bands)
    math.atan2(2.0, 7.0),   # 15.945 deg (n=997, 759!)
    math.atan2(3.0, 5.0),   # 30.964 deg
    math.atan2(2.0, 3.0),   # 33.690 deg
    math.atan2(1.0, 1.0),   # 45.000 deg
]


def _launch_smem(kernel, batches: int, threads: int, smem_bytes: int, *args):
    params = (ptr * len(args))(*(c.addressof(arg) for arg in args))
    gpu_guard.check()
    check(drv.cuLaunchKernel(kernel, batches, 1, 1, threads, 1, 1, smem_bytes, None, params, None))
    check(drv.cuCtxSynchronize())


def _center_rect(arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Center arr (N, 3) at (0, 0) using exact corner bbox; return (centered, W, H)."""
    q = np.asarray(arr, dtype=np.float64).copy()
    h = half_extent(q[:, 2])
    xmin, xmax = float((q[:, 0] - h).min()), float((q[:, 0] + h).max())
    ymin, ymax = float((q[:, 1] - h).min()), float((q[:, 1] + h).max())
    q[:, 0] -= 0.5 * (xmin + xmax)
    q[:, 1] -= 0.5 * (ymin + ymax)
    q[:, 2] = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    return q, xmax - xmin, ymax - ymin


def _inflated_rect_f(arr: np.ndarray, w: int, h: int) -> Tuple[float, float, np.ndarray]:
    """Compute exact zero-overlap inflated f = max(W-w, H-h) for a brick (or L when w=h=0)."""
    q, W0, H0 = _center_rect(arr)
    ov = sat_max_overlap(q)
    if ov > 0.0:
        scale = (1.0 + 1e-11) / (1.0 - ov)
        q[:, :2] *= scale
        q, W0, H0 = _center_rect(q)
    return max(W0 - w, H0 - h), -ov, q


def seed_karimi_tilted_brick(w: int, h: int, g: int, theta: float, rng: np.random.Generator,
                             dual: bool = False, orth_cols: int = 0) -> np.ndarray:
    """Parametric Mohsen Karimi / sliding-lane rational tilted brick seed in [0, w+0.7] x [0, h+0.7]."""
    N = w * h + g
    W_box = w + 0.72
    H_box = h + 0.72
    pts = []
    # Optional axis-aligned flank columns on right side
    w_tilt = W_box - orth_cols
    for i in range(orth_cols):
        for j in range(h):
            pts.append((W_box - 0.5 - i, 0.5 + j, 0.0))

    # Fill remaining [0, w_tilt] x [0, H_box] with tilted lattice at angle theta (or dual +/-theta)
    c_th, s_th = math.cos(theta), math.sin(theta)
    rad = 0.5 * (abs(c_th) + abs(s_th))
    # Scan integer lattice (u, v) in rotated coordinates
    cand = []
    bound = int(math.ceil(math.hypot(w_tilt, H_box))) + 3
    ph_u = float(rng.uniform(0.0, 1.0))
    ph_v = float(rng.uniform(0.0, 1.0))
    for u in range(-bound, bound + 1):
        for v in range(-bound, bound + 1):
            uu = u + ph_u
            vv = v + ph_v
            if dual and vv > 0.5 * (H_box * c_th + w_tilt * s_th):
                # Opposite-sign upper half chevron
                x = uu * c_th + vv * s_th
                y = -uu * s_th + vv * c_th
                ang = -theta
            else:
                x = uu * c_th - vv * s_th
                y = uu * s_th + vv * c_th
                ang = theta
            if rad - 0.12 <= x <= w_tilt - rad + 0.12 and rad - 0.12 <= y <= H_box - rad + 0.12:
                # Score interior points higher
                margin = min(x - rad, w_tilt - rad - x, y - rad, H_box - rad - y)
                cand.append((margin, x, y, ang))
    cand.sort(key=lambda t: -t[0])
    need = N - len(pts)
    for _, x, y, ang in cand[:max(0, need)]:
        pts.append((x, y, ang))
    # If still short, add jittered squares inside box so SA can anneal them in
    while len(pts) < N:
        pts.append((float(rng.uniform(0.5, W_box - 0.5)),
                    float(rng.uniform(0.5, H_box - 0.5)),
                    theta if rng.random() < 0.7 else 0.0))
    arr = np.asarray(pts[:N], dtype=np.float64)
    arr, _, _ = _center_rect(arr)
    return arr


def seed_liquid_crystal_brick(w: int, h: int, g: int, theta: float, nem_mode: int,
                              rng: np.random.Generator) -> np.ndarray:
    """Expanded jittered grid / nematic liquid-crystal seed for true from-scratch family discovery!"""
    N = w * h + g
    W0 = w + 1.15
    H0 = h + 1.15
    # Place on a slightly stretched grid of exact count N
    nx = max(2, int(round(math.sqrt(N * W0 / H0))))
    ny = max(2, int(math.ceil(N / nx)))
    xs = np.linspace(-0.5 * W0 + 0.55, 0.5 * W0 - 0.55, nx)
    ys = np.linspace(-0.5 * H0 + 0.55, 0.5 * H0 - 0.55, ny)
    gx, gy = np.meshgrid(xs, ys)
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    rng.shuffle(coords)
    coords = coords[:N]
    coords += rng.normal(0.0, 0.12, coords.shape)
    if nem_mode == 1:
        angs = np.where(rng.random(N) < 0.55, theta, 0.0) + rng.normal(0.0, 0.08, N)
    elif nem_mode == 2:
        r = rng.random(N)
        angs = np.where(r < 0.35, 0.0, np.where(r < 0.68, theta, -theta)) + rng.normal(0.0, 0.08, N)
    elif nem_mode == 3:
        angs = np.where(rng.random(N) < 0.5, theta, -theta) + rng.normal(0.0, 0.08, N)
    elif nem_mode == 4:
        angs = np.full(N, theta) + rng.normal(0.0, 0.06, N)
    else:
        angs = rng.uniform(-math.pi / 4.0, math.pi / 4.0, N)
    return np.column_stack([coords, angs])


class FamilyGPUEngine:
    def __init__(self, cu_path: Path = CU_PATH):
        self.cu_path = Path(cu_path)
        self.thermal = gpu_guard
        self.thermal.check()
        self.rng = np.random.default_rng()
        self._compile()

    def _compile(self):
        src = self.cu_path.read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, b'family_gpu_kernels.cu', 0, None, None) == 0
        opts = [b'--gpu-architecture=compute_86', b'--std=c++14']
        status = rtc.nvrtcCompileProgram(prog, len(opts), (c.c_char_p * len(opts))(*opts))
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
        self.k_sa_rect = ptr()
        self.k_f32_rect_crush = ptr()
        self.k_f64_rect_varF = ptr()
        check(drv.cuModuleGetFunction(c.byref(self.k_sa_rect), self.module, b'relax_sa_rect_warp'))
        check(drv.cuModuleGetFunction(c.byref(self.k_f32_rect_crush), self.module, b'relax_fire_f32_rect_crush'))
        check(drv.cuModuleGetFunction(c.byref(self.k_f64_rect_varF), self.module, b'relax_fire_f64_rect_varF'))
        # Prefer shared memory for single-wave 4-blocks/SM occupancy on SM_89
        try:
            drv.cuFuncSetCacheConfig(self.k_sa_rect, c.c_int(1))
        except Exception:
            pass

    @staticmethod
    def _sa_smem_bytes(n: int) -> int:
        # float4 pose[n] (16*n) + short cell_sq[256][12] (6144) + short s_nbc[10] (20)
        # + short active_list[n] (2*n) + uchar cell_cnt[256] (256) + 3*uchar[n] (3*n) + 12 + pad
        return 16 * n + 6144 + 20 + 2 * n + 256 + 3 * n + 64

    def run_sa_rect(
        self,
        pos_list: List[np.ndarray],
        wx_start: np.ndarray,
        hy_start: np.ndarray,
        wx_end: np.ndarray,
        hy_end: np.ndarray,
        t_start: np.ndarray,
        t_end: np.ndarray,
        dom_ang: np.ndarray,
        nem_w: np.ndarray,
        nem_mode: np.ndarray,
        move_mask: Optional[np.ndarray],
        seam_prob: np.ndarray,
        n_steps: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.thermal.check()
        B = len(pos_list)
        n = len(pos_list[0])
        assert n <= 1024
        pos4 = np.zeros((B, n, 4), dtype=np.float32)
        for b, p in enumerate(pos_list):
            pos4[b, :, :3] = p[:, :3].astype(np.float32)
        d_pos = upload(pos4)
        d_w0 = upload(np.ascontiguousarray(wx_start, dtype=np.float32))
        d_h0 = upload(np.ascontiguousarray(hy_start, dtype=np.float32))
        d_w1 = upload(np.ascontiguousarray(wx_end, dtype=np.float32))
        d_h1 = upload(np.ascontiguousarray(hy_end, dtype=np.float32))
        d_t0 = upload(np.ascontiguousarray(t_start, dtype=np.float32))
        d_t1 = upload(np.ascontiguousarray(t_end, dtype=np.float32))
        d_da = upload(np.ascontiguousarray(dom_ang, dtype=np.float32))
        d_nw = upload(np.ascontiguousarray(nem_w, dtype=np.float32))
        d_nm = upload(np.ascontiguousarray(nem_mode, dtype=np.int32))
        d_sp = upload(np.ascontiguousarray(seam_prob, dtype=np.float32))
        if move_mask is not None:
            d_mk = upload(np.ascontiguousarray(move_mask, dtype=np.uint8))
        else:
            d_mk = ptr(0)
        seeds = self.rng.integers(1, 2**31 - 1, size=B, dtype=np.uint32)
        d_sd = upload(seeds)
        d_angs = upload(np.zeros((B, n), dtype=np.float32))
        out_e = np.zeros(B, dtype=np.float32)
        d_e = upload(out_e)
        smem = self._sa_smem_bytes(n)
        try:
            _launch_smem(
                self.k_sa_rect, B, 32, smem,
                d_pos, d_w0, d_h0, d_w1, d_h1,
                d_t0, d_t1, d_da, d_nw, d_nm,
                d_mk, d_sp, d_sd, d_angs, d_e,
                c.c_int(n), c.c_int(n_steps),
            )
            download(d_pos, pos4)
            download(d_e, out_e)
        finally:
            for d in (d_pos, d_w0, d_h0, d_w1, d_h1, d_t0, d_t1, d_da, d_nw, d_nm, d_sp, d_sd, d_angs, d_e):
                drv.cuMemFree_v2(d)
            if move_mask is not None:
                drv.cuMemFree_v2(d_mk)
        return pos4[:, :, :3].astype(np.float64), out_e.astype(np.float64)

    def run_f32_rect_crush(
        self,
        pos_arr: np.ndarray,
        lx0: np.ndarray,
        ly0: np.ndarray,
        lx1: np.ndarray,
        ly1: np.ndarray,
        crush_steps: int = 350,
        ramp_steps: int = 250,
        release_steps: int = 1200,
        freeze_steps: int = 0,
        move_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.thermal.check()
        B, n, _ = pos_arr.shape
        threads = min(1024, ((n + 31) // 32) * 32)
        pos4 = np.zeros((B, n, 4), dtype=np.float32)
        pos4[:, :, :3] = pos_arr.astype(np.float32)
        d_pos = upload(pos4)
        d_x0 = upload(np.ascontiguousarray(lx0, dtype=np.float32))
        d_y0 = upload(np.ascontiguousarray(ly0, dtype=np.float32))
        d_x1 = upload(np.ascontiguousarray(lx1, dtype=np.float32))
        d_y1 = upload(np.ascontiguousarray(ly1, dtype=np.float32))
        d_mk = upload(np.ascontiguousarray(move_mask, dtype=np.uint8)) if move_mask is not None else ptr(0)
        e_buf = np.zeros((B, n), dtype=np.float32)
        d_e = upload(e_buf)
        try:
            _launch_smem(
                self.k_f32_rect_crush, B, threads, 0,
                d_pos, d_x0, d_y0, d_x1, d_y1, d_mk, d_e,
                c.c_int(n), c.c_int(crush_steps), c.c_int(ramp_steps),
                c.c_int(release_steps), c.c_int(freeze_steps),
                c.c_float(1e-4), c.c_float(1e-7),
            )
            download(d_pos, pos4)
            download(d_e, e_buf)
        finally:
            for d in (d_pos, d_x0, d_y0, d_x1, d_y1, d_e):
                drv.cuMemFree_v2(d)
            if move_mask is not None:
                drv.cuMemFree_v2(d_mk)
        return pos4[:, :, :3].astype(np.float64), e_buf.sum(axis=1).astype(np.float64)

    def run_f64_rect_varF(
        self,
        pos_arr: np.ndarray,
        w_base: np.ndarray,
        h_base: np.ndarray,
        f_init: np.ndarray,
        steps: int = 3500,
        gamma_start: float = 0.002,
        gamma_end: float = 2e-7,
        lock_x: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.thermal.check()
        B, n, _ = pos_arr.shape
        threads = min(1024, ((n + 31) // 32) * 32)
        pos4 = np.zeros((B, n, 4), dtype=np.float64)
        pos4[:, :, :3] = pos_arr.astype(np.float64)
        f_arr = np.ascontiguousarray(f_init, dtype=np.float64).copy()
        d_pos = upload(pos4)
        d_wb = upload(np.ascontiguousarray(w_base, dtype=np.float64))
        d_hb = upload(np.ascontiguousarray(h_base, dtype=np.float64))
        d_f = upload(f_arr)
        e_buf = np.zeros((B, n), dtype=np.float64)
        d_e = upload(e_buf)
        try:
            _launch_smem(
                self.k_f64_rect_varF, B, threads, 0,
                d_pos, d_wb, d_hb, d_f, d_e,
                c.c_int(n), c.c_int(steps),
                c.c_double(gamma_start), c.c_double(gamma_end),
                c.c_int(int(lock_x)),
            )
            download(d_pos, pos4)
            download(d_f, f_arr)
            download(d_e, e_buf)
        finally:
            for d in (d_pos, d_wb, d_hb, d_f, d_e):
                drv.cuMemFree_v2(d)
        return pos4[:, :, :3], f_arr, e_buf.sum(axis=1)

    def synthesize_brick_gpu(
        self,
        w: int,
        h: int,
        g: int,
        target_f: float,
        seed_bricks: Optional[List[dict]] = None,
        B: int = 256,
        sa_sweeps: int = 2400,
    ) -> List[Tuple[float, np.ndarray, str]]:
        """GPU-Native Rectangular Brick Factory for (w, h, g) targeting f = max(W-w, H-h) <= target_f!

        Builds B=256 diverse seeds across 4 families:
          - Regime 0 (25%): Mutated/re-compressed existing/neighbor bricks (if available) or Karimi single-sign
          - Regime 1 (25%): Parametric Mohsen Karimi rational-slope tilted bricks (single & dual chevron)
          - Regime 2 (25%): From-scratch Nematic Liquid-Crystal compression (single/dual rational bias)
          - Regime 3 (25%): Completely FREE from-scratch adiabatic liquid-crystal discovery (nem_mode=0)
        Then runs Single-Wave Rectangular Warp-SA -> Verlet-FP32 Aniso-Shear Crush -> Exact FP64 varF!
        """
        N = w * h + g
        assert N <= 1024
        seeds_pos = []
        wx0 = np.zeros(B, dtype=np.float32)
        hy0 = np.zeros(B, dtype=np.float32)
        wx1 = np.zeros(B, dtype=np.float32)
        hy1 = np.zeros(B, dtype=np.float32)
        t0 = np.zeros(B, dtype=np.float32)
        t1 = np.zeros(B, dtype=np.float32)
        dom_a = np.zeros(B, dtype=np.float32)
        nem_w = np.zeros(B, dtype=np.float32)
        nem_m = np.zeros(B, dtype=np.int32)
        sprob = np.zeros(B, dtype=np.float32)
        tags = []

        valid_donors = [b for b in (seed_bricks or []) if len(b['arr']) == N]
        # Also create neighbor-size donors (add/delete 1-2 squares) if same-N donors scarce
        near_donors = [b for b in (seed_bricks or []) if abs(len(b['arr']) - N) in (1, 2)]

        for b in range(B):
            th = RATIONAL_ANGLES[b % len(RATIONAL_ANGLES)]
            reg = (b * 4) // B
            f_end = target_f - 0.002 - 0.015 * ((b % 4) / 3.0)
            if reg == 0 and (valid_donors or near_donors):
                if valid_donors and (b % 3 != 2 or not near_donors):
                    d = valid_donors[b % len(valid_donors)]
                    op = ('id', 'flipx', 'flipy', 'rot180')[b % 4]
                    q, Wd, Hd = _center_rect(d4_brick(d, op)['arr'])
                    if (Wd > Hd) != (w > h):
                        q = q[:, [1, 0, 2]].copy(); q[:, 2] = -q[:, 2]
                    q[:, :2] += self.rng.normal(0.0, 0.025, (N, 2))
                    q[:, 2] += self.rng.normal(0.0, 0.02, N)
                    tags.append(f'donor_{d["tag"][:12]}')
                else:
                    d = near_donors[b % len(near_donors)]
                    q0, Wd, Hd = _center_rect(d['arr'])
                    if (Wd > Hd) != (w > h):
                        q0 = q0[:, [1, 0, 2]].copy(); q0[:, 2] = -q0[:, 2]
                    if len(q0) > N:
                        dist = np.abs(q0[:, 0]) / max(1.0, Wd) + np.abs(q0[:, 1]) / max(1.0, Hd) + self.rng.uniform(0, 0.2, len(q0))
                        keep = np.argsort(dist)[:N]
                        q = q0[keep].copy()
                    else:
                        extra = np.column_stack([
                            self.rng.uniform(-0.42 * w, 0.42 * w, N - len(q0)),
                            self.rng.uniform(-0.42 * h, 0.42 * h, N - len(q0)),
                            np.full(N - len(q0), th),
                        ])
                        q = np.vstack([q0, extra])
                    tags.append(f'morph_{d["tag"][:12]}')
                f_st = min(0.95, f_end + 0.015 + 0.08 * self.rng.random())
                t0[b] = 10.0 ** self.rng.uniform(-4.0, -2.0)
                t1[b] = 1e-9
                dom_a[b] = th; nem_w[b] = 0.0; nem_m[b] = 0
            elif reg == 1 or (reg == 0):
                dual = (b % 2 == 1)
                oc = (b % max(1, min(4, w - 2))) if (b % 3 == 0) else 0
                q = seed_karimi_tilted_brick(w, h, g, th, self.rng, dual=dual, orth_cols=oc)
                f_st = min(0.95, f_end + 0.06 + 0.14 * self.rng.random())
                t0[b] = 10.0 ** self.rng.uniform(-3.0, -1.6)
                t1[b] = 1e-9
                dom_a[b] = th
                nem_m[b] = 2 if dual else 1
                nem_w[b] = 0.0025 if (b % 4 != 3) else 0.0
                tags.append(f'karimi_{int(math.degrees(th))}d{"D" if dual else "S"}')
            elif reg == 2:
                nm = 1 + (b % 3)  # 1=single+orth, 2=dual+orth, 3=pure-tilt
                q = seed_liquid_crystal_brick(w, h, g, th, nm, self.rng)
                f_st = min(0.96, f_end + 0.10 + 0.16 * self.rng.random())
                q[:, 0] *= (w + f_st) / (w + 1.15)
                q[:, 1] *= (h + f_st) / (h + 1.15)
                t0[b] = 10.0 ** self.rng.uniform(-2.6, -1.4)
                t1[b] = 1e-9
                dom_a[b] = th
                nem_m[b] = nm
                nem_w[b] = 0.0035
                tags.append(f'nem{nm}_{int(math.degrees(th))}d')
            else:
                q = seed_liquid_crystal_brick(w, h, g, th, 0, self.rng)
                f_st = min(0.96, f_end + 0.12 + 0.18 * self.rng.random())
                q[:, 0] *= (w + f_st) / (w + 1.15)
                q[:, 1] *= (h + f_st) / (h + 1.15)
                t0[b] = 10.0 ** self.rng.uniform(-2.6, -1.4)
                t1[b] = 1e-9
                dom_a[b] = th
                nem_m[b] = 0
                nem_w[b] = 0.0
                tags.append('free_lc')
            wx0[b] = w + f_st; hy0[b] = h + f_st
            wx1[b] = w + f_end; hy1[b] = h + f_end
            seeds_pos.append(q)

        # Phase 1: Single-Wave Rectangular Warp-SA
        n_steps = max(700_000, min(1_800_000, sa_sweeps * N))
        sa_pos, sa_e = self.run_sa_rect(
            seeds_pos, wx0, hy0, wx1, hy1, t0, t1, dom_a, nem_w, nem_m, None, sprob, n_steps
        )

        # Select balanced top 64 (top 16 from each of the 4 regimes!) for Phase 2 Crush + Phase 3 Exact FP64 varF
        picked = []
        q_size = B // 4
        for reg in range(4):
            sub_idx = np.arange(reg * q_size, (reg + 1) * q_size)
            order = sub_idx[np.argsort(sa_e[sub_idx])][:16]
            picked.extend(order.tolist())
        K = len(picked)
        p_arr = sa_pos[picked]
        p_tags = [tags[i] for i in picked]

        # Phase 2: Multi-Round Verlet-FP32 Rectangular Aniso-Shear Crush (B=64, 6 rounds!) + Unbiased FP32 Heal!
        lx1 = np.full(K, float(w + target_f - 0.004), dtype=np.float32)
        ly1 = np.full(K, float(h + target_f - 0.004), dtype=np.float32)
        for rd in range(6):
            sh = self.rng.uniform(-0.035, 0.035, size=K).astype(np.float32)
            cr = self.rng.uniform(0.005, 0.028, size=K).astype(np.float32)
            lx0_c = lx1 - cr + sh
            ly0_c = ly1 - cr - sh
            p_arr, _ = self.run_f32_rect_crush(p_arr, lx0_c, ly0_c, lx1, ly1, crush_steps=300, ramp_steps=200, release_steps=800)
        # Stage-2b Unbiased FP32 Overlap-Heal (drops residual gap 1000x before FP64 varF!)
        p_arr, _ = self.run_f32_rect_crush(p_arr, lx1, ly1, lx1, ly1, crush_steps=0, ramp_steps=0, release_steps=1200)

        # Phase 3a: Exact FP64 varF broad screen from feasible inflated f_inf (never squashed raw bbox!)
        wb = np.full(K, float(w), dtype=np.float64)
        hb = np.full(K, float(h), dtype=np.float64)
        f_init = np.array([min(target_f + 0.16, _inflated_rect_f(p_arr[k], w, h)[0]) for k in range(K)], dtype=np.float64)
        p64, f64, _ = self.run_f64_rect_varF(p_arr, wb, hb, f_init, steps=2600, gamma_start=0.0005, gamma_end=5e-7)

        # Evaluate exact zero-overlap inflated f for all 64, keep top 8 for Stage-3b deep 6000-step FP64 polish!
        scored = []
        for k in range(K):
            f_inf, _, q_inf = _inflated_rect_f(p64[k], w, h)
            scored.append((f_inf, k, q_inf))
        scored.sort(key=lambda x: x[0])
        top_k = [x[1] for x in scored[:8]]
        p_top = p64[top_k]
        f_top = np.array([scored[i][0] for i in range(len(top_k))], dtype=np.float64)
        p_deep, _, _ = self.run_f64_rect_varF(
            p_top, np.full(len(top_k), float(w)), np.full(len(top_k), float(h)), f_top,
            steps=6000, gamma_start=1.5e-4, gamma_end=2e-7,
        )

        out = []
        for idx_i, orig_k in enumerate(top_k):
            f_inf, _, q_inf = _inflated_rect_f(p_deep[idx_i], w, h)
            out.append((f_inf, q_inf, p_tags[orig_k]))
        out.sort(key=lambda x: x[0])
        return out

    def melt_and_compress_batch(
        self,
        cands: List[Tuple[np.ndarray, np.ndarray, float, str]],
        L_inc: float,
        sa_sweeps_mask: int = 900,
        sa_sweeps_full: int = 600,
        crush_rounds: int = 8,
    ) -> List[Tuple[float, np.ndarray, float, str]]:
        """Compress a batch of assembled global family candidates for a single target n!

        Each item in `cands` is `(arr (n,3), melt_mask (n,) uint8, dom_ang_rad, tag)`.
        Pipeline:
          1. GPU Strict Masked-Seam Warp-SA (melts ONLY the kiss/junction/seam squares!)
          2. GPU Full-Box Epitaxial Release Warp-SA (unfreezes whole crystal at L_inc - delta)
          3. GPU Multi-Round Verlet-FP32 Anisotropic-Shear Crush (slides bricks & AA seas together!)
          4. Two-Stage Exact FP64 varL (broad 2400-step -> Stage-2 top-6 7000-step laser-precision!)
        Returns sorted list of `(L_inf, arr_inf, gap, tag)`.
        """
        if not cands:
            return []
        B = len(cands)
        n = len(cands[0][0])
        pos_list = []
        masks = np.zeros((B, n), dtype=np.uint8)
        dom_a = np.zeros(B, dtype=np.float32)
        tags = []
        for b, (arr, msk, da, tag) in enumerate(cands):
            q, _, _ = _center_rect(arr)
            pos_list.append(q)
            masks[b] = np.asarray(msk, dtype=np.uint8)
            dom_a[b] = float(da)
            tags.append(tag)

        # Stage 1: Strict Masked-Seam Warp-SA (melts kiss/junction/seam cleanly while protecting cores!)
        # Only run masked stage if average active fraction < 0.85
        act_frac = float(masks.mean())
        if act_frac < 0.85 and act_frac > 0.01 and sa_sweeps_mask > 0:
            wx0 = np.array([float(L_inc + 0.010 + 0.045 * ((b % 8) / 7.0)) for b in range(B)], dtype=np.float32)
            hy0 = wx0.copy()
            wx1 = np.array([float(L_inc - 0.001 - 0.006 * (((b // 8) % 4) / 3.0)) for b in range(B)], dtype=np.float32)
            hy1 = wx1.copy()
            t0 = np.array([10.0 ** (-3.8 + 1.5 * ((b % 4) / 3.0)) for b in range(B)], dtype=np.float32)
            t1 = np.full(B, 1e-9, dtype=np.float32)
            nw = np.zeros(B, dtype=np.float32)
            nm = np.zeros(B, dtype=np.int32)
            sp = np.ones(B, dtype=np.float32)  # >= 0.999 -> strict masked melt!
            n_act_med = max(20, int(np.median(masks.sum(axis=1))))
            n_steps_m = max(60_000, min(300_000, sa_sweeps_mask * n_act_med))
            p_m, _ = self.run_sa_rect(pos_list, wx0, hy0, wx1, hy1, t0, t1, dom_a, nw, nm, masks, sp, n_steps_m)
            pos_list = [p_m[b] for b in range(B)]

        # Stage 2: Full-Box Soft-Seam-Biased Epitaxial Release Warp-SA
        if sa_sweeps_full > 0:
            wx0 = np.array([float(L_inc + 0.005 + 0.025 * ((b % 4) / 3.0)) for b in range(B)], dtype=np.float32)
            hy0 = wx0.copy()
            wx1 = np.array([float(L_inc - 0.001 - 0.007 * ((b % 4) / 3.0)) for b in range(B)], dtype=np.float32)
            hy1 = wx1.copy()
            t0 = np.array([10.0 ** (-4.0 + 1.4 * ((b % 4) / 3.0)) for b in range(B)], dtype=np.float32)
            t1 = np.full(B, 1e-9, dtype=np.float32)
            nw = np.zeros(B, dtype=np.float32)
            nm = np.zeros(B, dtype=np.int32)
            sp = np.full(B, 0.75, dtype=np.float32)  # 75% seam-focused, 25% whole-box equilibration
            n_steps_f = max(100_000, min(400_000, sa_sweeps_full * n))
            p_sa, _ = self.run_sa_rect(pos_list, wx0, hy0, wx1, hy1, t0, t1, dom_a, nw, nm, masks, sp, n_steps_f)
        else:
            p_sa = np.stack(pos_list, axis=0)

        # Stage 3: Verlet-FP32 Anisotropic-Shear Crush (first 2 rounds seam-frozen if masked, then full box!)
        p_cr = p_sa.copy()
        l_end = np.full(B, float(L_inc - 0.0015), dtype=np.float32)
        for rd in range(crush_rounds):
            sh = self.rng.uniform(-0.025, 0.025, size=B).astype(np.float32) if (rd % 2 == 1) else np.zeros(B, dtype=np.float32)
            cr = self.rng.uniform(0.004, 0.024, size=B).astype(np.float32)
            fsteps = 250 if (rd == 0 and act_frac < 0.85) else 0
            p_cr, _ = self.run_f32_rect_crush(
                p_cr, l_end - cr + sh, l_end - cr - sh, l_end, l_end,
                crush_steps=320, ramp_steps=200, release_steps=900,
                freeze_steps=fsteps, move_mask=masks if fsteps > 0 else None,
            )

        # Stage 4a: Exact FP64 varL broad screen (w_base=0, h_base=0 -> f == L!)
        wb = np.zeros(B, dtype=np.float64)
        hb = np.zeros(B, dtype=np.float64)
        L_init = np.array([min(L_inc + 0.08, max(L_inc, max(_center_rect(p_cr[b])[1], _center_rect(p_cr[b])[2]))) for b in range(B)], dtype=np.float64)
        p64, L64, _ = self.run_f64_rect_varF(p_cr, wb, hb, L_init, steps=2400, gamma_start=0.0015, gamma_end=2e-7)

        scored = []
        for b in range(B):
            L_inf, gap, q_inf = _inflated_rect_f(p64[b], 0, 0)
            scored.append((L_inf, b, gap, q_inf))
        scored.sort(key=lambda x: x[0])

        # Stage 4b: Laser-precision 7500-step FP64 varL on top 6!
        top_idx = [x[1] for x in scored[:min(6, B)]]
        p_top = p64[top_idx]
        L_top = np.array([scored[i][0] for i in range(len(top_idx))], dtype=np.float64)
        p_deep, _, _ = self.run_f64_rect_varF(
            p_top, np.zeros(len(top_idx)), np.zeros(len(top_idx)), L_top,
            steps=7500, gamma_start=1.0e-4, gamma_end=2.0e-7,
        )

        out = []
        for i, orig_b in enumerate(top_idx):
            L_inf, gap, q_inf = _inflated_rect_f(p_deep[i], 0, 0)
            out.append((L_inf, q_inf, gap, tags[orig_b]))
        out.sort(key=lambda x: x[0])
        return out


if __name__ == '__main__':
    from family_bricks import BrickCatalog
    t0 = time.monotonic()
    eng = FamilyGPUEngine()
    cat = BrickCatalog(); cat.load()
    print(f'Compiled family_gpu_kernels.cu cleanly in {time.monotonic()-t0:.2f}s! Catalog={len(cat.by_shape)} shapes', flush=True)
    # 1. Exact energy verification
    b0 = cat.by_shape[(6, 12, 7)][0]
    q0, W0, H0 = _center_rect(b0['arr'])
    p_out, e_out = eng.run_sa_rect(
        [q0], np.array([W0]), np.array([H0]), np.array([W0]), np.array([H0]),
        np.array([1e-9]), np.array([1e-9]), np.array([0.46]),
        np.array([0.0]), np.array([0]), None, np.array([0.0]), 1,
    )
    print(f'Exactness check 6x12g7 (f={b0["f"]:.5f}): gpu_e={e_out[0]:.3e}, cpu_pen={sat_total_penalty(p_out[0]):.3e}', flush=True)
    # 2. Test calibrated GPU Brick Factory on 4 real Pareto holes!
    for w, h, g, cur_f, tgt_f in [
        (6, 12, 7, 0.8961, 0.84),
        (9, 16, 5, 0.6963, 0.66),
        (6, 14, 9, 0.9283, 0.88),
        (10, 10, 5, 0.7893, 0.76),
    ]:
        donors = []
        for dw in (-1, 0, 1):
            for dh in (-1, 0, 1):
                for dg in (-1, 0, 1):
                    for key in [(w + dw, h + dh, g + dg), (h + dh, w + dw, g + dg)]:
                        if key in cat.by_shape:
                            donors.extend(cat.by_shape[key])
        t1 = time.monotonic()
        res = eng.synthesize_brick_gpu(w, h, g, target_f=tgt_f, seed_bricks=donors, B=256, sa_sweeps=9000)
        dt = time.monotonic() - t1
        print(f'GPU Brick Factory ({w}x{h} g={g} N={w*h+g}) cur_f={cur_f:.5f} in {dt:.2f}s:', flush=True)
        for fv, qv, tg in res[:4]:
            ang = ((qv[:, 2] + math.pi / 4) % (math.pi / 2)) - math.pi / 4
            nt = int(np.sum(np.abs(ang) > 0.02))
            print(f'  NEW_f={fv:.6f} (gain={cur_f - fv:+.6f}) tilt={nt}/{w*h+g} ov={sat_max_overlap(qv):.1e} tag={tg}', flush=True)
