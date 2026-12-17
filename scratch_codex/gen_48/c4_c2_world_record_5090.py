"""Gen 48B: Native C4 / C2 / Free-Symmetry Melting-First RTX 5090 Crystallizer!

Directly exploits TWO huge discoveries from our 4 research subagents:
  1. Across n=309..1000, we have ZERO (0/692) C4-symmetric packings, yet ALL of our
     f>=0.91 world-record crushers (157 < 13.000, 209 -4.9mm, 240 -5.1mm, 273 -5.8mm, 308)
     are EXACT C4-symmetric Core-Wing Sheared Pinwheels! And C2-symmetry (180-deg) matches
     491 (-8.3mm), 261 (-7.8mm), 367, 332, and all m^2+1 slabs!
  2. Fixing the frozen-gas SA catastrophe: Phase 1 truly MELTS at T=0.025..0.08, Phase 2
     keeps nematic rational crystal guidance ACTIVE right through jamming, Phase 3 quenches
     unbiased into our 0.125s FP64 `GPUAlmLbfgsEngine` (which also relaxes symmetry for
     bonus asymmetric gains!) -> `fast_exact_polish` -> atomic 1000x2 dual certification!
"""
from __future__ import annotations
import argparse, ctypes as c, json, math, os, sys, time, warnings
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
GEN36 = ROOT / 'scratch_codex' / 'gen_36'
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN12_SQP = ROOT / 'scratch_codex' / 'gen_12' / 'sqp'
sys.path[:0] = [
    str(HERE), str(GEN47), str(GEN36), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
]

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
    assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success

from family_bricks import sat_max_overlap, half_extent, extract_subbricks_from_packing, BrickCatalog
from cert_publish import CertifiedBookManager

CU_PATH = HERE / 'gpu_c4_c2_crystallizer_5090.cu'

# High-value C4 (n mod 4 in {0,1}) frontier: empty 309..1000 + integer-ceiling breakers + Göbel locks!
C4_TARGETS = [
    # Screaming integer-ceiling breakers & low-n high-leverage C4!
    89, 133, 156, 181, 208, 241, 276, 277, 309, 341, 344, 345,
    380, 384, 421, 461, 465, 553, 604, 605, 653, 656, 708, 820, 937, 940, 997, 1000,
    # Also test C4-symmetric m^2+1 (m even -> m^2+1 == 1 mod 4!! e.g. 101, 145, 197, 257, 325, 401, 485, 577, 677, 785, 901!)
    101, 145, 197, 257, 325, 401, 485, 577, 677, 785, 901,
]

# High-value C2 / Free targets (0.8229 clones + Göbel 45d + Top-20 laggers + 274/383!)
C2_FREE_TARGETS = [
    51, 53, 66, 68, 86, 103, 105, 106, 122, 124, 125, 147, 150, 151,
    170, 173, 174, 175, 177, 199, 201, 203, 232, 242, 258, 264, 266, 274,
    295, 303, 327, 331, 342, 362, 370, 371, 373, 383, 408, 448, 449, 466,
    530, 582, 585, 602, 636, 643, 685, 785, 819, 842, 853, 938, 962,
]


def _worker_init():
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    sys.path[:0] = [
        str(HERE), str(GEN47), str(GEN36), str(GEN35), str(GEN12_SQP), str(DATA), str(ROOT),
        str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps'),
    ]
    import warnings as _w
    from scipy.optimize import linprog as _lp, OptimizeWarning as _OW
    with _w.catch_warnings():
        _w.filterwarnings('ignore', 'Unrecognized options', _OW)
        assert _lp([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success


def _cpu_polish_job(task):
    n, q_in, L_inc, L_ref, tag, budget = task
    if (ROOT / 'STOP_CODEX.txt').exists():
        return (n, 1e9, None, tag)
    try:
        from fast_exact_polish import fast_polish_candidate
        bL, bq = fast_polish_candidate(q_in, L_inc, L_ref, budget=budget)
        return (n, bL, bq, tag)
    except Exception:
        return (n, 1e9, None, tag)


class GPUCrystallizerEngine:
    def __init__(self, cu_path: Path = CU_PATH):
        from gpu_runtime import rtc, drv, ptr, size, check
        from thermal_guard import gpu_guard
        self.drv, self.ptr, self.size, self.check = drv, ptr, size, check
        self.thermal = gpu_guard
        self.thermal.check()
        src = Path(cu_path).read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, b'gpu_c4_c2_crystallizer_5090.cu', 0, None, None) == 0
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
        self.k_crys = ptr()
        check(drv.cuModuleGetFunction(c.byref(self.k_crys), self.module, b'c4_c2_crystallize_warp'))
        try:
            drv.cuFuncSetCacheConfig(self.k_crys, c.c_int(1))
        except Exception:
            pass

    def run_crystallize(
        self,
        pos_init: np.ndarray,  # (B, n, 3) float32
        sym_fold: int,
        L0_arr: np.ndarray,
        L1_arr: np.ndarray,
        Tm_arr: np.ndarray,
        Te_arr: np.ndarray,
        th_arr: np.ndarray,
        nw_arr: np.ndarray,
        nm_arr: np.ndarray,
        total_moves: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B, n, _ = pos_init.shape
        pos_h = np.ascontiguousarray(pos_init, dtype=np.float32)
        seeds_h = rng.integers(1, 0x7FFFFFFF, size=B, dtype=np.uint32)
        out_E_h = np.zeros(B, dtype=np.float32)

        def alloc_up(arr: np.ndarray):
            arr_c = np.ascontiguousarray(arr)
            p = self.ptr()
            self.check(self.drv.cuMemAlloc_v2(c.byref(p), self.size(max(64, arr_c.nbytes))))
            self.check(self.drv.cuMemcpyHtoD_v2(p, self.ptr(arr_c.ctypes.data), self.size(arr_c.nbytes)))
            return p

        d_pos = alloc_up(pos_h)
        d_L0 = alloc_up(L0_arr.astype(np.float32))
        d_L1 = alloc_up(L1_arr.astype(np.float32))
        d_Tm = alloc_up(Tm_arr.astype(np.float32))
        d_Te = alloc_up(Te_arr.astype(np.float32))
        d_th = alloc_up(th_arr.astype(np.float32))
        d_nw = alloc_up(nw_arr.astype(np.float32))
        d_nm = alloc_up(nm_arr.astype(np.int32))
        d_sd = alloc_up(seeds_h)
        d_E = alloc_up(out_E_h)

        try:
            a_B = c.c_int(B); a_n = c.c_int(n); a_sf = c.c_int(sym_fold); a_mv = c.c_int(total_moves)
            args = (a_B, a_n, a_sf, d_pos, d_L0, d_L1, d_Tm, d_Te, d_th, d_nw, d_nm, d_sd, a_mv, d_E)
            params = (self.ptr * len(args))(*(c.addressof(x) for x in args))
            self.thermal.check()
            self.check(self.drv.cuLaunchKernel(self.k_crys, B, 1, 1, 32, 1, 1, 0, None, params, None))
            self.check(self.drv.cuCtxSynchronize())
            self.check(self.drv.cuMemcpyDtoH_v2(self.ptr(pos_h.ctypes.data), d_pos, self.size(pos_h.nbytes)))
            self.check(self.drv.cuMemcpyDtoH_v2(self.ptr(out_E_h.ctypes.data), d_E, self.size(out_E_h.nbytes)))
        finally:
            for p in (d_pos, d_L0, d_L1, d_Tm, d_Te, d_th, d_nw, d_nm, d_sd, d_E):
                self.drv.cuMemFree_v2(p)
        return pos_h.astype(np.float64), out_E_h.astype(np.float64)


def _make_sym_batch(
    n: int, sym_fold: int, B: int, L_tgt: float, p0: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate B diverse melting-first initial states for exact sym_fold in {4, 2, 1}."""
    K = n // sym_fold
    has_cen = n - K * sym_fold
    pos = np.zeros((B, n, 3), dtype=np.float32)
    L0 = np.zeros(B, dtype=np.float32)
    L1 = np.zeros(B, dtype=np.float32)
    Tm = np.zeros(B, dtype=np.float32)
    Te = np.full(B, 1e-7, dtype=np.float32)
    th = np.zeros(B, dtype=np.float32)
    nw = np.zeros(B, dtype=np.float32)
    nm = np.zeros(B, dtype=np.int32)

    # Full q=2..7 rational crystal ladder (including 8.13d, 9.46d, 11.31d, 14.04d for high-m C4 Diamond-Pinwheels!)
    ang_pool = [
        math.radians(8.13), math.radians(9.46), math.radians(11.31), math.radians(14.04),
        math.radians(16.26), math.radians(17.75), math.radians(18.92), math.radians(21.80),
        math.radians(23.50), math.radians(24.65), math.radians(26.57), math.radians(43.60),
    ]

    for b in range(B):
        t_ang = ang_pool[b % len(ang_pool)]
        if (b // len(ang_pool)) % 2 == 1:
            t_ang = -t_ang
        th[b] = float(t_ang)
        L1[b] = float(L_tgt - 0.008 * ((b % 5) / 4.0))
        L0[b] = float(L_tgt + 0.18 + 0.30 * ((b // 5) % 4) / 3.0)
        Tm[b] = float(10.0 ** (-1.65 + 0.55 * ((b % 4) / 3.0)))
        # Spatial nematic fields (3=C4 Diamond, 4=C4 Swiss-Cross, 5=C2 Diagonal-Ribbon, 6=L-Bend) prevent ortho collapse!
        if sym_fold == 4:
            nm[b] = 3 if (b % 5 < 3) else (4 if (b % 5 == 3) else 1)
            nw[b] = float(0.010 + 0.018 * ((b % 3) / 2.0))
        elif sym_fold == 2:
            nm[b] = 5 if (b % 4 < 2) else (3 if (b % 4 == 2) else 2)
            nw[b] = float(0.008 + 0.014 * ((b % 3) / 2.0))
        else:
            nm[b] = 6 if (b % 3 < 2) else 5
            nw[b] = float(0.008 + 0.014 * ((b % 3) / 2.0))

        H0 = 0.5 * float(L0[b])
        if sym_fold == 4:
            # Place K representatives in Q1 [0, H0] x [0, H0]: outer corner orth + inner tilted cross!
            if b % 3 == 0:
                # Pure random liquid in Q1
                pos[b, :K, 0] = rng.uniform(0.3, H0 - 0.5, K)
                pos[b, :K, 1] = rng.uniform(0.0, H0 - 0.5, K)
                pos[b, :K, 2] = rng.choice([0.0, t_ang], size=K) + rng.normal(0, 0.15, K)
            else:
                # Structured C4 Core-Wing Pinwheel warm-liquid: corner orth block + tilted core/wings!
                rad_c = H0 * (0.45 + 0.35 * ((b // 7) % 4) / 3.0)
                pts = rng.uniform(0.15, H0 - 0.45, (K, 2))
                in_corner = (pts[:, 0] > rad_c * 0.65) & (pts[:, 1] > rad_c * 0.65)
                ang = np.where(in_corner, 0.0, t_ang) + rng.normal(0, 0.12, K)
                pos[b, :K, :2] = pts
                pos[b, :K, 2] = ang
            if has_cen:
                pos[b, K * 4, 2] = t_ang
        elif sym_fold == 2:
            # Place K representatives in upper half-plane y >= 0
            if b % 4 == 0 and len(p0) == n:
                # Symmetrized half of incumbent p0 (for deep barrier escape!)
                top_idx = np.argsort(p0[:, 1])[-K:]
                pos[b, :K] = p0[top_idx].astype(np.float32)
                pos[b, :K, :2] += rng.normal(0, 0.25, (K, 2))
                pos[b, :K, 2] += rng.normal(0, 0.18, K)
            else:
                pos[b, :K, 0] = rng.uniform(-H0 + 0.5, H0 - 0.5, K)
                pos[b, :K, 1] = rng.uniform(0.0, H0 - 0.5, K)
                # Mix diagonal ribbon / vertical slab / random!
                if b % 3 == 1:
                    in_rib = np.abs(pos[b, :K, 0] + pos[b, :K, 1]) < 0.32 * float(L0[b])
                    pos[b, :K, 2] = np.where(in_rib, t_ang, 0.0) + rng.normal(0, 0.12, K)
                else:
                    pos[b, :K, 2] = rng.choice([0.0, t_ang, -t_ang], size=K) + rng.normal(0, 0.15, K)
            if has_cen:
                pos[b, K * 2, 2] = t_ang
        else:
            # Free symmetry (sym_fold = 1): 40% melted incumbent, 60% cold L-bend / random!
            if b < int(0.35 * B) and len(p0) == n:
                pos[b] = p0.astype(np.float32)
                pos[b, :, :2] += rng.normal(0, 0.30, (n, 2))
                pos[b, :, 2] += rng.normal(0, 0.25, n)
            else:
                pos[b, :, 0] = rng.uniform(-H0 + 0.5, H0 - 0.5, n)
                pos[b, :, 1] = rng.uniform(-H0 + 0.5, H0 - 0.5, n)
                cut = float(rng.uniform(-0.2 * H0, 0.3 * H0))
                in_o = (pos[b, :, 0] > cut) & (pos[b, :, 1] > cut)
                pos[b, :, 2] = np.where(in_o, 0.0, t_ang) + rng.normal(0, 0.15, n)
    return pos, L0, L1, Tm, Te, th, nw, nm


def _safe_ov(arr: np.ndarray) -> float:
    if not np.isfinite(arr).all():
        return 999.0
    try:
        return float(sat_max_overlap(arr))
    except Exception:
        return 999.0


def main():
    from gpu_engine import normalize_pose, basin_dist_d4, D4BasinSet, topo_sig
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine
    from cross_shell_chevron_5090 import _drop_worst_overlapping
    from brick_sniper import extract_extended_bricks

    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['c4', 'c2', 'both'], default='both')
    ap.add_argument('--targets', type=int, nargs='*', default=None)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--moves', type=int, default=2_400_000)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--rounds', type=int, default=1)
    args = ap.parse_args()

    t_start = time.monotonic()
    mgr = CertifiedBookManager()
    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    _ = [f.result() for f in [pool.submit(os.getpid) for _ in range(args.workers)]]
    crys = GPUCrystallizerEngine()
    alm = GPUAlmLbfgsEngine()
    cat = BrickCatalog()
    cat.load()
    stones_dir = GEN35 / 'stones'
    stones_dir.mkdir(parents=True, exist_ok=True)
    stop_path = ROOT / 'STOP_CODEX.txt'
    rng = np.random.default_rng(int(time.time()) & 0xFFFFFFFF)

    if args.targets:
        queue = [(n, 4 if (n % 4 in (0, 1) and args.mode != 'c2') else 2) for n in args.targets]
    elif args.mode == 'c4':
        queue = [(n, 4) for n in C4_TARGETS]
    elif args.mode == 'c2':
        queue = [(n, 2) for n in C2_FREE_TARGETS]
    else:
        queue = [(n, 4) for n in C4_TARGETS] + [(n, 2) for n in C2_FREE_TARGETS] + [(n, 1) for n in C2_FREE_TARGETS[:30]]

    print(f'=== GEN 48B+ SPATIAL C4/C2/FREE MELTING-FIRST CRYSTALLIZER | B={args.B} moves={args.moves/1e6:.1f}M | queue={len(queue)} | book={mgr.path.name} ===', flush=True)

    total_wins = 0
    total_gain = 0.0
    wins_log = []

    with pool:
        for rd in range(args.rounds):
            if stop_path.exists():
                break
            for idx_q, (n, sf) in enumerate(queue, 1):
                if stop_path.exists():
                    break
                if sf == 4 and (n % 4 not in (0, 1)):
                    sf = 2
                t0 = time.monotonic()
                mgr.reload()
                L_inc = float(mgr.Ls[n])
                L_ref = float(mgr.ref.get(n, L_inc))
                L_tgt = min(L_inc, L_ref) - 0.004
                p0 = normalize_pose(mgr.gs[n])

                # Scale moves down slightly for tiny n, keep high for K >= 60!
                n_moves = args.moves if sf == 4 else int(args.moves * (1.2 if sf == 2 else 1.5))
                pos_in, L0, L1, Tm, Te, th, nw, nm = _make_sym_batch(n, sf, args.B, L_tgt, p0, rng)
                p_crys, E_crys = crys.run_crystallize(pos_in, sf, L0, L1, Tm, Te, th, nw, nm, n_moves, rng)
                dt_crys = time.monotonic() - t0

                # Pick top 170 lowest-energy crystallized states -> full-FP64 GPU ALM-LBFGS (symmetry released!)
                ord_e = np.argsort(np.where(np.isfinite(E_crys), E_crys, 1e9))[:170]
                t1 = time.monotonic()
                p_alm, L_alm, v_alm = alm.polish_two_stage([p_crys[k] for k in ord_e], L_init=L1[ord_e], top_f64=170)
                dt_alm = time.monotonic() - t1

                ovs = np.array([_safe_ov(p_alm[k]) for k in range(len(ord_e))])
                ok = (ovs < 1e-6) & np.isfinite(L_alm)
                best_gpu_L = float(L_alm[ok].min()) if ok.any() else 999.0

                # Select top D4-diverse candidates strictly gated near L_inc (or beating L_inc!)
                sc = L_alm + 30.0 * np.maximum(0.0, ovs)
                ord_a = np.argsort(sc)
                dset = D4BasinSet(thresh=0.025)
                cpu_jobs = []
                for ci, k in enumerate(ord_a[:64]):
                    if not np.isfinite(L_alm[k]) or ovs[k] > 0.045:
                        continue
                    if L_alm[k] > L_inc + 0.0055 and len(cpu_jobs) >= 2:
                        break
                    qn = normalize_pose(p_alm[k])
                    if dset.is_novel(qn):
                        dset.add(qn)
                        bud = 14.0 if L_alm[k] < L_inc + 0.0010 else 6.0
                        cpu_jobs.append((n, p_alm[k], L_inc, L_ref, f'c{sf}_r{rd}_{ci}', bud))
                        if len(cpu_jobs) >= 8:
                            break

                # BONUS: For C4 integer-ceiling targets like n=384, 276, 604, 1000, ALSO check n-1 & n-2 if best_gpu_L < ceil!
                win_cands = []
                new_st = 0
                best_cpu_L = 1e9
                dt_cpu = 0.0
                if cpu_jobs:
                    tc = time.monotonic()
                    res_list = list(pool.map(_cpu_polish_job, cpu_jobs))
                    dt_cpu = time.monotonic() - tc
                    mgr.reload()
                    L_cur = float(mgr.Ls[n])
                    for rn, rL, rq, rtg in res_list:
                        if rq is None:
                            continue
                        if rL < best_cpu_L:
                            best_cpu_L = rL
                        if rL < L_cur - 1e-7:
                            win_cands.append((rn, rq, rtg))
                        elif rL < L_cur + 0.006:
                            d4v = basin_dist_d4(normalize_pose(rq), p0)
                            if d4v > 0.045:
                                sf_p = stones_dir / f'stone-n{n}-g48_{rtg}_{int(round(1e6*(rL-L_cur))):+d}u.npz'
                                if not sf_p.exists():
                                    np.savez_compressed(sf_p, Q=rq, L=rL, deficit=rL - L_cur, d4=d4v, tag=rtg)
                                    new_st += 1

                    # Cascade check: if a C4 breakthrough at n (e.g. 384 < 20.0, 276 < 17.0) ALSO beats n-1 or n-2!
                    if best_cpu_L < 1e8:
                        best_res = min([r for r in res_list if r[2] is not None], key=lambda x: x[1], default=None)
                        if best_res is not None:
                            for dn in (1, 2):
                                nm1 = n - dn
                                if nm1 >= 20 and best_res[1] < float(mgr.Ls[nm1]) - 1e-6:
                                    q_sub = _drop_worst_overlapping(best_res[2], dn)
                                    win_cands.append((nm1, q_sub, f'{best_res[3]}_d{dn}'))

                print(f'[{idx_q:3d}/{len(queue)}] n={n:4d} C{sf} inc={L_inc:.6f} ref={L_ref:.6f} | '
                      f'CRYS({dt_crys:4.1f}s, Emin={float(np.nanmin(E_crys)):.2e}) ALM({dt_alm:.2f}s, ok={ok.sum():3d}) '
                      f'gpu_dL={L_inc-best_gpu_L:+.6f} | CPU({len(cpu_jobs)}j,{dt_cpu:4.1f}s) '
                      f'cpu_dL={(L_inc-best_cpu_L) if best_cpu_L<1e8 else -9.999:+.6f} wins={len(win_cands)} +st={new_st}',
                      flush=True)

                if win_cands:
                    rep = mgr.try_certify_and_publish(win_cands[:4], gen_tag=f'gen48b_c{sf}', cascade_lshell=True, polish_cascade=True)
                    if rep and rep.get('wins'):
                        wins_log.append(rep)
                        total_wins += len(rep['wins'])
                        total_gain += float(rep.get('gain', 0.0))
                        added_b = 0
                        for wn in rep['wins']:
                            for b in extract_subbricks_from_packing(mgr.gs[wn], f'g48b_{wn}') + extract_extended_bricks(mgr.gs[wn], f'eg48b_{wn}'):
                                if cat.add(b, check_ov=False):
                                    added_b += 1
                        if added_b:
                            cat.save()

    alm.close()
    (HERE / 'gen48b_c4c2_summary.json').write_text(json.dumps(dict(
        elapsed_sec=round(time.monotonic() - t_start, 1),
        final_book=mgr.path.name,
        final_worse=str(mgr.worse_score),
        total_wins=total_wins,
        total_gain=total_gain,
        wins=wins_log,
    ), indent=2), encoding='utf8')
    print(f'\nGEN 48B C4/C2 CRYSTALLIZER DONE in {(time.monotonic()-t_start)/60:.1f}m | best={mgr.path.name} | wins={total_wins} | gain={total_gain:+.7f}', flush=True)


if __name__ == '__main__':
    main()
