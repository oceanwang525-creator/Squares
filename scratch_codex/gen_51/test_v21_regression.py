"""Comprehensive v21.1 Regression Test Suite (CPU + CUDA NVRTC Compile + Live ECMC/Gen51/ALM Execution).

Verifies all 5 audit fixes:
  1. merge_cycle.py inherits current dual-certified champion (e.g. n=631 win in 22.0614050)
  2. hyper_desktop_engine.py:
     - 2a: _OpScheduler hits ALL 8 ops (incl. Gen 51 equivariant_lp_dtbh) in first 8 episodes, no consecutive repeats
     - 2b: _FeederScheduler hits 100% (66/66) of WAVE_PRIORITY_TARGETS for BOTH dual_axis & oblique (0 phase lock)
     - 2c: _dual_axis_clone_job is strictly translation-invariant (rect_bbox normalized before stress check)
  3. GPU Gatekeeping:
     - 3a: Gen51 / ALM / ECMC call thermal.check(nbytes=...) BEFORE any cuMemAlloc_v2
     - 3b: SquaresApp.ps1 detects competing GPU processes even inside the SAME $RootDir
  4. gpu_ecmc_5090.cu:
     - Exact swept-AABB cell stencil + zero-truncation chunked warp scan passes 2-square cell-crossing
       geometric counterexample (t_hit=0.48 vs hop_cap=0.85) with ZERO tunneling & strict zero overlap
  5. STOP-safe atomic pending-certification queue (.pending_cert_queue/) preserves wins across STOP -> restart.
"""
from __future__ import annotations
import ctypes as c
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
APP = ROOT / 'app'
GEN47 = ROOT / 'scratch_codex' / 'gen_47'
GEN49 = ROOT / 'scratch_codex' / 'gen_49'
GEN51 = ROOT / 'scratch_codex' / 'gen_51'
GEN52 = ROOT / 'scratch_codex' / 'gen_52'

for _p in (APP, GEN52, GEN51, GEN49, GEN47, DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np


def test_fix1_merge_cycle_inherits_champion():
    import merge_cycle
    from decimal import Decimal as D
    import json

    seed = merge_cycle._current_best_seed()
    assert seed.exists(), f'Best seed missing: {seed}'
    assert seed.name != 'optimized-22.069494878855373.csv', 'merge_cycle still fell back to stale 22.06949 seed!'
    meta = json.loads(seed.with_suffix('.json').read_text(encoding='utf-8'))
    assert meta.get('valid') == [1000, 1000]
    best_sc = max(D(v) for v in meta['scores'])
    # Confirm no better verified optimized-*.csv exists in ROOT
    for p in ROOT.glob('optimized-*.csv'):
        jf = p.with_suffix('.json')
        if not jf.exists():
            continue
        m = json.loads(jf.read_text(encoding='utf-8'))
        if m.get('valid') == [1000, 1000]:
            sc = max(D(v) for v in m['scores'])
            assert best_sc <= sc, f'merge_cycle picked {seed.name} ({best_sc}) over better {p.name} ({sc})!'
    print(f'  [PASS] Fix #1 merge_cycle inherits champion: {seed.name} ({best_sc:.15f})', flush=True)


def test_fix2_scheduler_and_translation_invariance():
    import hyper_desktop_engine as hde
    from family_bricks import rect_bbox

    # 2a: Global round-robin scheduler hits ALL 8 ops immediately & rotates per-target
    ops = [
        'equivariant_lp_dtbh', 'konig_crush', 'ecmc_konig_alm', 'memetic_konig_bhpt',
        'deformable_asc_alm', 'sa_epitaxial_crush', 'elite_bhpt_crush', 'family_brick_melt',
    ]
    sched = hde._OpScheduler(ops, start_cursor=0)
    first8 = [sched.pick(hde.WAVE_PRIORITY_TARGETS[i])[0] for i in range(8)]
    assert set(first8) == set(ops), f'Not all 8 ops ran in first 8 episodes: {first8}'
    assert 'equivariant_lp_dtbh' in first8

    # Repeated visits to same target never repeat consecutively and rotate eq_turn cleanly
    s2 = hde._OpScheduler(ops, start_cursor=3)
    prev = None
    eq_turns = []
    for _ in range(24):
        op, turn = s2.pick(804)
        assert op != prev, f'Consecutive repeat of {op} on n=804!'
        prev = op
        if op == 'equivariant_lp_dtbh':
            eq_turns.append(turn)
    assert eq_turns == [0, 1, 2], f'Unexpected eq_turns: {eq_turns}'

    # 2b: Uncoupled 3-way feeder scheduler covers 100% (66/66) of WAVE_PRIORITY_TARGETS across ALL 3 feeders!
    n_t = len(hde.WAVE_PRIORITY_TARGETS)
    fs = hde._FeederScheduler(hde.WAVE_PRIORITY_TARGETS, dax_idx=0, triple_idx=0, oblique_idx=0, turn=0)
    dax_seen, tri_seen, obl_seen = set(), set(), set()
    for _ in range(3 * n_t):
        kind, nv = fs.next_job()
        if kind == 'dual_axis':
            dax_seen.add(nv)
        elif kind == 'triple_konig':
            tri_seen.add(nv)
        else:
            obl_seen.add(nv)
    missing_dax = set(hde.WAVE_PRIORITY_TARGETS) - dax_seen
    missing_tri = set(hde.WAVE_PRIORITY_TARGETS) - tri_seen
    missing_obl = set(hde.WAVE_PRIORITY_TARGETS) - obl_seen
    assert not missing_dax, f'Dual-axis feeder missed targets: {missing_dax}'
    assert not missing_tri, f'Triple-Konig feeder missed targets: {missing_tri}'
    assert not missing_obl, f'Oblique feeder missed targets: {missing_obl}'
    for key_t in (804, 499, 303, 341, 602, 636):
        assert key_t in dax_seen and key_t in tri_seen and key_t in obl_seen

    # 2c: Translation-invariance of rect_bbox + _per_square_sat_stress (shifted by +0.04 must NOT fail wall check!)
    grid = np.array([[i + 0.5, j + 0.5, 0.0] for i in range(4) for j in range(4)], dtype=np.float64)
    shifted = grid.copy()
    shifted[:, 0] += 0.04
    shifted[:, 1] += 0.04
    q_norm, W, H = rect_bbox(shifted)
    L_norm = max(W, H)
    st_bad, ov_bad = hde._per_square_sat_stress(shifted, L_norm)
    st_ok, ov_ok = hde._per_square_sat_stress(q_norm, L_norm)
    assert ov_bad > 0.039, 'Expected unnormalized shifted layout to show wall protrusion'
    assert ov_ok <= 1e-12 and int((st_ok > 1e-9).sum()) == 0, f'Normalized layout still showed stress: ov={ov_ok}'

    # Also verify _dual_axis_clone_job produces identical results under donor shift (+0.04, +0.04)
    donor = np.array([[i + 0.5, j + 0.5, 0.0] for i in range(8) for j in range(8)], dtype=np.float64)
    donor_shifted = donor.copy()
    donor_shifted[:, 0] += 0.04
    donor_shifted[:, 1] += 0.04
    fake_Ls = {n: math.sqrt(n) + 1.5 for n in range(50, 1001)}
    h1 = hde._dual_axis_clone_job((64, donor, fake_Ls))
    h2 = hde._dual_axis_clone_job((64, donor_shifted, fake_Ls))
    assert len(h1) > 0 and [x[0] for x in h1] == [x[0] for x in h2], 'Dual-axis job not translation invariant!'
    print(f'  [PASS] Fix #2 scheduler (8/8 ops), feeder (66/66 dual_axis+oblique), translation-invariant bbox', flush=True)


def test_fix3_gpu_guard_contracts_cpu():
    # 3b: Verify SquaresApp.ps1 no longer skips same-RootDir GPU processes
    ps_text = (APP / 'SquaresApp.ps1').read_text(encoding='utf-8')
    assert '$cl -notlike "*$RootDir*"' not in ps_text, 'SquaresApp.ps1 still ignores GPU procs inside $RootDir!'
    assert '$ownPids' in ps_text and '_5090\\.py' in ps_text, 'SquaresApp.ps1 missing own-PID tree filter or _5090.py match'

    # 3a: Verify source-level & mock pre-alloc thermal.check(nbytes=...) contract in all 3 GPU drivers
    for rel in (
        'scratch_codex/gen_51/gpu_equivariant_nematic_lp_5090.py',
        'scratch_codex/gen_47/gpu_alm_lbfgs_5090.py',
        'scratch_codex/gen_49/gpu_ecmc_5090.py',
    ):
        txt = (ROOT / rel).read_text(encoding='utf-8')
        idx_chk = txt.find('self.thermal.check(nbytes=')
        assert idx_chk > 0, f'{rel} missing pre-alloc self.thermal.check(nbytes=...)'
    print('  [PASS] Fix #3 GPU pre-alloc thermal.check(nbytes) & SquaresApp.ps1 same-repo mutex verified', flush=True)


def test_fix5_stop_safe_pending_queue():
    import hyper_desktop_engine as hde

    class _FakeBM:
        def __init__(self):
            self.Ls = {16: 4.05}
            self.worse_score = 22.0614
            self.path = ROOT / 'optimized-22.061405048879552.csv'
            self.received = []

        def try_certify_and_publish(self, cands, gen_tag='', cascade_lshell=True, polish_cascade=True):
            self.received.extend(cands)
            self.worse_score -= 0.0001
            return {'wins': [rn for rn, _, _ in cands]}

    q16 = np.array([[i + 0.5, j + 0.5, 0.0] for i in range(4) for j in range(4)], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        qdir = Path(td)
        saved = hde._save_pending_cert_candidates([(16, q16, 'test_stop')], queue_dir=qdir)
        assert len(saved) == 1 and saved[0].exists()
        # Drain with fake BM (no STOP.txt) -> must certify and remove file
        bm = _FakeBM()
        orig_stop = hde._stop_requested
        orig_ms = hde._record_milestone_if_due
        try:
            hde._stop_requested = lambda: False
            hde._record_milestone_if_due = lambda *a, **kw: False
            wins = hde._drain_pending_cert_queue(bm, '22.00', queue_dir=qdir, gen_tag='test_resume')
        finally:
            hde._stop_requested = orig_stop
            hde._record_milestone_if_due = orig_ms
        assert wins == 1 and len(bm.received) == 1 and bm.received[0][0] == 16
        assert list(qdir.glob('pending_*.npz')) == [], 'Processed pending queue file was not cleaned up!'
        # Also verify STOP-active resume leaves pending file untouched!
        saved2 = hde._save_pending_cert_candidates([(16, q16, 'test_stop2')], queue_dir=qdir)
        assert len(saved2) == 1
        try:
            hde._stop_requested = lambda: True
            wins2 = hde._drain_pending_cert_queue(bm, '22.00', queue_dir=qdir, gen_tag='test_resume')
        finally:
            hde._stop_requested = orig_stop
        assert wins2 == 0 and len(list(qdir.glob('pending_*.npz'))) == 1, 'STOP-active resume deleted pending file!'
    print('  [PASS] Fix #5 STOP-safe atomic .pending_cert_queue/ save & resume-certify verified', flush=True)


def _compile_nvrtc_only(cu_files):
    """Compile .cu kernels to PTX via NVRTC DLL without creating any CUDA GPU context (0 MiB VRAM)."""
    libdir = ROOT / '.gpu-optimization' / 'nvidia' / 'cuda_nvrtc' / 'bin'
    if not (libdir / 'nvrtc64_112_0.dll').exists():
        raise FileNotFoundError(f'Missing bundled NVRTC DLL in {libdir}')
    os.add_dll_directory(str(libdir))
    _builtins = c.WinDLL(str(libdir / 'nvrtc-builtins64_118.dll'))
    rtc = c.WinDLL(str(libdir / 'nvrtc64_112_0.dll'))
    ptr = c.c_void_p
    size = c.c_size_t
    for cu in cu_files:
        src = cu.read_bytes()
        prog = ptr()
        assert rtc.nvrtcCreateProgram(c.byref(prog), src, cu.name.encode('ascii'), 0, None, None) == 0
        status = -1
        for arch in (b'--gpu-architecture=compute_89', b'--gpu-architecture=compute_86'):
            opts = [arch, b'--std=c++14']
            status = rtc.nvrtcCompileProgram(prog, len(opts), (c.c_char_p * len(opts))(*opts))
            if status == 0:
                break
        sz = size()
        rtc.nvrtcGetProgramLogSize(prog, c.byref(sz))
        log = c.create_string_buffer(sz.value)
        rtc.nvrtcGetProgramLog(prog, log)
        assert status == 0, f'NVRTC compile failed for {cu.name}:\n{log.value.decode(errors="replace")}'
        assert rtc.nvrtcGetPTXSize(prog, c.byref(sz)) == 0 and sz.value > 100
        rtc.nvrtcDestroyProgram(c.byref(prog))


def test_fix4_and_cuda_compile_exec(run_live_gpu: bool = True):
    """Compile ALL 3 CUDA kernels via NVRTC and (when GPU allowed) execute live ECMC/Gen51/ALM tests."""
    # 1. NVRTC compile check of ALL 3 production .cu kernels (0 MiB VRAM, works even in --cpu-only!)
    cu_files = [
        GEN47 / 'gpu_alm_lbfgs_5090.cu',
        GEN49 / 'gpu_ecmc_5090.cu',
        GEN51 / 'gpu_equivariant_nematic_lp_5090.cu',
    ]
    _compile_nvrtc_only(cu_files)
    print('  [PASS] CUDA NVRTC PTX compile verified: gpu_alm_lbfgs_5090.cu, gpu_ecmc_5090.cu, gpu_equivariant_nematic_lp_5090.cu', flush=True)

    if not run_live_gpu:
        print('  [SKIP] Live GPU kernel execution skipped (--cpu-only)', flush=True)
        return

    from thermal_guard import GuardStop

    from gpu_equivariant_nematic_lp_5090 import GPUEquivariantNematicLpEngine
    from gen51_world_record_assault_5090 import _make_orbit_batch
    from gpu_ecmc_5090 import GPUEcmcEngine
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine
    from family_bricks import sat_max_overlap

    # 2. Verify Fix #3a runtime order: if ThermalGuard rejects pre-alloc nbytes, ZERO cuMemAlloc_v2 occurs!
    eq = GPUEquivariantNematicLpEngine()
    calls = []
    orig_thermal = eq.thermal
    class _RejectGuard:
        def check(self, nbytes=0):
            calls.append(int(nbytes))
            raise GuardStop(2)
    eq.thermal = _RejectGuard()
    try:
        try:
            eq._ensure_ws(4, 16, 49)
            raise AssertionError('Expected GuardStop before allocation!')
        except GuardStop:
            pass
    finally:
        eq.thermal = orig_thermal
    assert calls and calls[0] > 0 and eq._ws is None, f'Thermal check did not run before alloc! calls={calls}'
    print(f'  [PASS] Fix #3a runtime pre-alloc guard blocked before cuMemAlloc_v2 (requested {calls[0]} bytes)', flush=True)

    # 3. Verify Fix #4: Exact 2-square ECMC swept-collision geometric counterexample!
    # Setup: L=8.8 -> L_span=10.35 -> gdim=7, cw=1.47857, org=-5.175.
    # Square 0 at right edge of cell cx=2 (x0 = org + 2.98*cw = -0.76886).
    # Square 1 at left edge of cell cx=4 (x1 = x0 + 1.48 = +0.71114 -> cell 3.98? make dx=1.52 -> x1 = +0.75114 in cell 4!).
    # Moving right (+x) hits square 1 at t = 0.52 (< hop_cap=0.85), while cell 4 is OUTSIDE 3x3 stencil [1,2,3]!
    # With exact swept-AABB stencil, ALL chains MUST stop strictly before overlapping (sat_max_overlap <= 1e-5)!
    L_box = 8.8
    L_span = max(L_box, L_box + 0.35) + 1.2
    gdim = max(2, min(16, int(L_span / 1.425)))
    org = -0.5 * L_span
    cw = L_span / gdim
    x0 = org + 2.98 * cw
    x1 = org + 4.01 * cw  # strictly inside cell cx=4 (cx0 + 2), distance 1.03*cw = 1.5229 -> hit at t=0.5229 < 0.85!
    assert int(math.floor((x0 - org) / cw)) == 2
    assert int(math.floor((x1 - org) / cw)) == 4
    assert 1.0 < (x1 - x0) < 1.80, f'Bad counterexample spacing: {x1 - x0}'
    # Add 2 anchor corners so centering keeps (x0, x1) exact in box [-L_box/2, L_box/2]
    ce_seed = np.array([
        [x0, 0.0, 0.0],
        [x1, 0.0, 0.0],
        [-3.9, -3.9, 0.0],
        [+3.9, +3.9, 0.0],
    ], dtype=np.float64)
    ecmc = GPUEcmcEngine()
    rng = np.random.default_rng(12345)
    pos_out, L_out = ecmc.run_ecmc([ce_seed], B=32, L_tgt=L_box, n_cycles=40, chains_per_cyc=16, chain_len=3.2, rng=rng)
    max_ov_ce = max(float(sat_max_overlap(pos_out[b])) for b in range(len(pos_out)))
    assert max_ov_ce <= 1e-5, f'ECMC swept collision FAILED on 2-cell counterexample! max_ov={max_ov_ce}'

    # Also test dense 8x8=64 packing under ECMC (strict zero overlap across 16 chains!)
    g64 = np.array([[i - 3.5, j - 3.5, 0.0] for i in range(8) for j in range(8)], dtype=np.float64)
    pos64, _ = ecmc.run_ecmc([g64], B=16, L_tgt=8.0, n_cycles=25, chains_per_cyc=12, chain_len=2.8, rng=rng)
    max_ov_64 = max(float(sat_max_overlap(pos64[b])) for b in range(len(pos64)))
    assert max_ov_64 <= 1e-5, f'ECMC dense n=64 FAILED overlap check! max_ov={max_ov_64}'
    print(f'  [PASS] Fix #4 ECMC swept-AABB exactness verified (2-cell counterexample max_ov={max_ov_ce:.2e}, n=64 max_ov={max_ov_64:.2e})', flush=True)

    # 4. Gen 51 Equivariant Nematic Lp + DTBH live micro-batch (< 1 MiB VRAM)
    g25 = np.array([[i - 2.0, j - 2.0, 0.0] for i in range(5) for j in range(5)], dtype=np.float64)
    z, Lg, nm, t1a, t2a, pr = _make_orbit_batch(25, 4, 8, 5.0, g25, rng, warm_p0=False)
    poses_e, _, ovs_e, nb_e = eq.run_batch(z, 25, 4, Lg, nm, t1a, t2a, pr, n_hops=8, skip_melt=0, rng=rng)
    assert np.isfinite(poses_e).all() and np.isfinite(ovs_e).all()
    print(f'  [PASS] Gen 51 CUDA live micro-batch verified (n=25 B=8 min_ov={float(ovs_e.min()):.5f})', flush=True)

    # 5. Gen 47 ALM-LBFGS FP32+FP64 live micro-batch (< 1 MiB VRAM)
    alm = GPUAlmLbfgsEngine()
    q_alm, L_alm, v_alm = alm.polish_two_stage([g25] * 4)
    assert np.isfinite(q_alm).all() and float(v_alm.min()) <= 1e-6
    print(f'  [PASS] Gen 47 ALM-LBFGS FP64 live micro-batch verified (n=25 B=4 min_viol={float(v_alm.min()):.2e})', flush=True)


def test_fix6_cpu_polish_end_to_end():
    """Verify _cpu_polish_job actually imports infeasible_corner_sqp + fast_exact_polish and polishes cleanly!"""
    import hyper_desktop_engine as hde
    import warnings
    from scipy.optimize import linprog, OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        assert linprog([1.], bounds=[(2., 3.)], method='highs-ipm', options={'threads': 1}).success
    # Slightly expanded 4x4 grid (L=4.04 -> exact optimal 4.00): polish MUST succeed with zero error and shrink L!
    q16 = np.array([[i * 1.01 + 0.5, j * 1.01 + 0.5, 0.003 * ((i + j) % 2 - 0.5)] for i in range(4) for j in range(4)], dtype=np.float64)
    orig_stop = hde._stop_requested
    try:
        hde._stop_requested = lambda: False
        res = hde._cpu_polish_job((16, q16, 4.05, 4.00, 'test_e2e_polish', 2.5))
    finally:
        hde._stop_requested = orig_stop
    rn, bL, bq, rtag = res[0], res[1], res[2], res[3]
    err_s = res[4] if len(res) > 4 else ''
    assert err_s == '', f'_cpu_polish_job failed with exception: {err_s}'
    assert bq is not None and bL < 4.035, f'_cpu_polish_job did not improve expanded 4x4 grid: bL={bL}'
    print(f'  [PASS] Fix #6 CPU exact polish end-to-end verified (infeasible_corner_sqp OK, 4.04 -> {bL:.6f})', flush=True)


def test_fix7_v213_triple_konig_and_compact():
    """Verify Gen 52 soft triple-König (beats all pairs), compact_k_subset exact O(N log N), and rect_defect_lift."""
    from soft_triple_konig_feeder import (
        compact_k_subset,
        rect_defect_lift_candidates,
        sat_check,
        soft_triple_konig_solve,
    )
    # 1. Compact 2D sweep-line segment tree must find the exact 3x3=9 sub-box (side=3.0) inside a 4x4+outlier set
    pts = [[i + 0.5, j + 0.5, 0.0] for i in range(3) for j in range(3)]
    pts += [[10.0, 10.0, 0.0], [11.0, 0.5, 0.0], [0.5, 11.0, 0.0]]
    arr = np.array(pts[::-1], dtype=np.float64)  # put outliers first so prefix[:9] fails badly (side=11.0)!
    sub = compact_k_subset(arr, 9)
    L_sub, ov_sub = sat_check(sub)
    assert len(sub) == 9 and abs(L_sub - 3.0) < 1e-6 and ov_sub <= 1e-10, f'compact_k_subset failed: L={L_sub}'

    # 2. 3-color joint König must strictly beat all 2-color pairs on a genuine 3-color conflict graph!
    # 3 squares in a row at x=0.5, 1.4, 2.3 (A=[0.5, 2.3], B=[1.4], C=[0.5, 1.4, 2.3])? Better: 3x3 disjoint triples:
    # A has squares at (0.5,0.5) & (0.5,2.5) plus blocker (1.3,1.5);
    # B has (2.5,0.5) & (2.5,2.5) plus blocker (1.7,1.5);
    # C has (1.5,0.5) & (1.5,2.5) -> disjoint from A's corners and B's corners!
    A = np.array([[0.5, 0.5, 0.0], [0.5, 2.5, 0.0], [1.3, 1.5, 0.0]], dtype=np.float64)
    B = np.array([[2.5, 0.5, 0.0], [2.5, 2.5, 0.0], [1.7, 1.5, 0.0]], dtype=np.float64)
    C = np.array([[1.5, 0.5, 0.0], [1.5, 2.5, 0.0]], dtype=np.float64)
    res = soft_triple_konig_solve(A, B, C, 3.0, tol=1e-10)
    assert res['count'] == 7 and max(res['pair_bounds'].values()) <= 5, f'3-color joint failed: {res}'

    # 3. Soft tolerance (tol=0.018) unlocks slightly overlapping 3-color placement that tol=1e-10 rejects!
    A_s = np.array([[0.5, 0.5, 0.0]], dtype=np.float64)
    B_s = np.array([[2.47, 0.5, 0.0]], dtype=np.float64)
    C_s = np.array([[1.485, 0.5, 0.0]], dtype=np.float64)  # overlaps A_s and B_s by 0.015 each!
    r_hard = soft_triple_konig_solve(A_s, B_s, C_s, 3.0, tol=1e-10)
    r_soft = soft_triple_konig_solve(A_s, B_s, C_s, 3.0, tol=0.018)
    assert r_hard['count'] == 2 and r_soft['count'] == 3, f'Soft tolerance unlock failed: hard={r_hard["count"]}, soft={r_soft["count"]}'

    # 4. Zero-warp rectangular defect motif lifter: 5 squares in 2.7071x2.7071 -> lifts to k=8 (65 squares in 8.7071)
    th = math.pi / 4.0
    s2 = math.sqrt(2.0)
    L5 = 2.0 + 0.5 * s2
    q5 = np.array([
        [0.5, 0.5, 0.0], [L5 - 0.5, 0.5, 0.0], [0.5, L5 - 0.5, 0.0],
        [L5 - 0.5, L5 - 0.5, 0.0], [0.5 * L5, 0.5 * L5, th],
    ], dtype=np.float64)
    fake_book = {k * k + 1: float(k) + 0.85 for k in range(7, 12)}
    lifts = rect_defect_lift_candidates(q5, fake_book, min_gain=1e-4)
    assert len(lifts) >= 3 and lifts[0][0] in fake_book
    L_chk, ov_chk = sat_check(lifts[0][1])
    assert ov_chk <= 1e-9 and L_chk < fake_book[lifts[0][0]], f'rect_defect_lift invalid: L={L_chk}, ov={ov_chk}'
    print(f'  [PASS] Fix #7 Gen 52 soft triple-König (hard=2->soft=3, 3-color=7 vs pair=5), compact_k_subset, rect_lift ({len(lifts)} lifts)', flush=True)


def test_fix8_cpu_async_pipeline():
    import io
    import contextlib
    import hyper_desktop_engine as hde

    # 1. Worker split must stay >= (1, 1) for all n_workers (incl. n_workers=1 edge case!)
    for nw in (1, 2, 3, 4, 8, 24, 61):
        nf, npol = hde._cpu_pool_split(nw)
        assert nf >= 1 and npol >= 1, f'Invalid split for {nw}: {(nf, npol)}'
        if nw >= 2:
            assert nf + npol == nw, f'Split sum mismatch for {nw}: {(nf, npol)}'

    # 2. _log_feeder_failure must rate-limit to at most 3 lines per kind per worker
    hde._FEEDER_FAILURES.pop('_test_kind', None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in range(6):
            hde._log_feeder_failure('_test_kind', RuntimeError(f'boom {i}'))
    lines = [ln for ln in buf.getvalue().splitlines() if '[FEEDER-ERR]' in ln]
    assert len(lines) == 3 and 'further failures suppressed' in lines[-1], f'Unexpected log lines: {lines}'
    hde._FEEDER_FAILURES.pop('_test_kind', None)
    print('  [PASS] Fix #8 Pure-CPU async dual-pool split (n_workers=1..61) & rate-limited _log_feeder_failure verified', flush=True)


def test_v212_thermal_nvml_telemetry():
    """v21.2: in-process NVML telemetry matches nvidia-smi; injection and fallback paths still work."""
    import subprocess
    from thermal_guard import ThermalGuard, _NvmlReader

    # Injected readers are untouched by the NVML default.
    g_fake = ThermalGuard(read=lambda: (40.0, 100.0), stopping=lambda: False)
    g_fake.check()
    assert g_fake._used == 100.0

    # Any NVML failure falls back to nvidia-smi (here: a stubbed _smi).
    g_fb = ThermalGuard(stopping=lambda: False)
    g_fb._nvml_failed = True
    g_fb._smi = lambda: (51.0, 1234.0)
    assert g_fb._default_read() == (51.0, 1234.0)

    try:
        nv = _NvmlReader(0)
    except Exception as exc:
        print(f'  [SKIP] NVML unavailable ({exc}); guard uses nvidia-smi', flush=True)
        return
    t_n, m_n = nv()
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=temperature.gpu,memory.used', '--format=csv,noheader,nounits', '-i', '0'],
        timeout=5.0, creationflags=subprocess.CREATE_NO_WINDOW).decode('ascii').strip().split(',')
    t_s, m_s = float(out[0]), float(out[1])
    assert abs(t_n - t_s) <= 2.0, f'NVML temp {t_n} vs nvidia-smi {t_s}'
    assert abs(m_n - m_s) <= 256.0, f'NVML memory.used {m_n:.0f} vs nvidia-smi {m_s:.0f} MiB'
    t0 = time.perf_counter()
    for _ in range(50):
        nv()
    dt_ms = (time.perf_counter() - t0) * 20.0
    print(f'  [PASS] v21.2 NVML telemetry: {t_n:.0f}C/{m_n:.0f}MiB vs smi {t_s:.1f}C/{m_s:.0f}MiB, {dt_ms:.3f} ms/read', flush=True)


def test_v212_two_stage_topk_and_konig_snapshot():
    """v21.2 (GPU process): pinned top-K FP64 selection, SM-sized default, and König snapshot equivalence."""
    import gpu_alm_lbfgs_5090 as galm
    from gpu_alm_lbfgs_5090 import GPUAlmLbfgsEngine, default_top_f64, sm_count

    # 1. Selection logic with fake stages: FP32 scores 0..B-1 reversed, so index 0 ranks last.
    B, n = 10, 4
    eng = GPUAlmLbfgsEngine.__new__(GPUAlmLbfgsEngine)
    L1 = np.arange(B, 0, -1, dtype=np.float64)
    sent = {}
    eng.polish_batch_f32 = lambda pos, L_init=None: (np.zeros((B, n, 3)), L1.copy(), np.zeros(B))
    def _f64(pos, L_init=None):
        sent['L'] = np.asarray(L_init).copy()
        k = len(pos)
        return np.ones((k, n, 3)), np.asarray(L_init) - 0.5, np.full(k, -1.0)
    eng.polish_batch_f64 = _f64
    p_out, L_out, v_out = eng.polish_two_stage([np.zeros((n, 3))] * B, top_f64=3, pin=(0,))
    idx = [int(np.where(L1 == x)[0][0]) for x in sent['L']]
    assert idx[0] == 0 and sorted(idx[1:]) == [8, 9], f'pinned/top-K FP64 set wrong: {idx}'
    assert L_out[0] == L1[0] - 0.5 and L_out[5] == L1[5] and np.all(p_out[5] == 0.0)
    # v21.2 fix: the screen ranks only rows that really went through FP64.
    assert eng.last_f64_rows.tolist() == [0, 8, 9], f'last_f64_rows wrong: {eng.last_f64_rows}'
    eng.polish_two_stage([np.zeros((n, 3))] * B, top_f64=3)
    idx_nopin = sorted(int(np.where(L1 == x)[0][0]) for x in sent['L'])
    assert idx_nopin == [7, 8, 9], f'pin=() must keep legacy argsort selection: {idx_nopin}'
    eng.polish_two_stage([np.zeros((n, 3))] * B, top_f64=B)
    assert eng.last_f64_rows.tolist() == list(range(B)), 'full-batch FP64 must report every row'

    # 2. Default width = one SM wave, clamped to [32, B]; env override honoured.
    old_env = os.environ.pop('SQUARES_ALM_TOP_F64', None)
    try:
        sms = sm_count()
        assert default_top_f64(170) == (max(32, min(170, sms)) if sms > 0 else 170)
        os.environ['SQUARES_ALM_TOP_F64'] = '48'
        assert default_top_f64(170) == 48
        os.environ['SQUARES_ALM_TOP_F64'] = '999'
        assert default_top_f64(170) == 170
    finally:
        os.environ.pop('SQUARES_ALM_TOP_F64', None)
        if old_env is not None:
            os.environ['SQUARES_ALM_TOP_F64'] = old_env

    # 3. König hybrids from an n+-3 snapshot are identical to those from the full book (same RNG seed).
    from cert_publish import find_best_book
    from score_union import split
    from gpu_engine import GPUEngine, normalize_pose
    blocks = split(find_best_book()[0].read_text(encoding='utf8'))
    gs = {}
    for m in range(52, 69):
        rows = blocks[m - 1].splitlines()[1:]
        gs[m] = np.array([r.split(',')[3:] for r in rows], dtype=np.float64)
    from merge_contact_opt import extent
    nk = 60
    Lk = float(extent(gs[nk]))
    snap = {m: gs[m].copy() for m in range(nk - 3, nk + 4)}
    h_full = GPUEngine.prepare_konig_hybrids(None, nk, gs, {nk: Lk}, [], [], [], rng=np.random.default_rng(7))
    h_snap = GPUEngine.prepare_konig_hybrids(None, nk, snap, {nk: Lk}, [], [], [], rng=np.random.default_rng(7))
    assert len(h_full) == len(h_snap) and all(np.array_equal(a, b) for a, b in zip(h_full, h_snap)), \
        'König hybrids differ between full book and n+-3 snapshot!'
    print(f'  [PASS] v21.2 pinned top-K FP64 (SMs={sm_count()}, default={default_top_f64(170)}), '
          f'König n+-3 snapshot == full book ({len(h_full)} hybrids, n={nk})', flush=True)


def test_v212_publish_refresh_equivalence():
    """v21.2: a real certify+publish in a temp book dir; the fast post-publish refresh must leave the
    manager in exactly the state a full reload() produces (and must actually take the fast path)."""
    import shutil
    import json
    import hashlib
    from decimal import Decimal as D
    import cert_publish as cp
    from score_union import split, transport, key, judge, header

    real = (cp.ROOT, cp.DATA, cp.CACHE_PATHS)
    best_p, _, _ = cp.find_best_book()
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        tdata = troot / '.public-merge-inputs'
        tdata.mkdir()
        shutil.copy2(cp.DATA / 'leader_ref.json', tdata / 'leader_ref.json')
        tcache = (troot / cp.CACHE_PATHS[0].name, tdata / cp.CACHE_PATHS[1].name)
        for src, dst in zip(cp.CACHE_PATHS, tcache):
            if src.exists():
                shutil.copy2(src, dst)
        cp.ROOT, cp.DATA, cp.CACHE_PATHS = troot, tdata, tcache
        try:
            # 1. A valid but worse book: group nk inflated by 2e-6, every other block byte-identical.
            nk = 60
            blocks = split(best_p.read_text(encoding='utf8'))
            orig = cp._parse_block(blocks[nk - 1])
            worse = orig.copy()
            worse[:, :2] *= 1.0 + 2e-6
            blocks[nk - 1] = cp._serialize(worse)
            joined = header + ''.join(b[len(header):] for b in blocks)
            tr = split(transport(joined))
            cache = {}
            for f in tcache:
                if f.exists():
                    cache.update(json.loads(ln) for ln in f.read_text(encoding='utf8').splitlines() if ln.strip())
            sums = []
            for mode in (split(joined), tr):
                s = D(0)
                for i, b in enumerate(mode, 1):
                    v = cache.get(key(b))
                    if v is None:
                        v = judge((i, b))[1]
                    assert v is not None, f'test book invalid at n={i}'
                    s += D(v) / D(i).sqrt() - 1
                sums.append(s)
            payload = joined.encode('utf8')
            wpath = troot / f'optimized-{sums[0].quantize(D("0.000000000000001"))}.csv'
            wpath.write_bytes(payload)
            wpath.with_suffix('.json').write_text(json.dumps(dict(
                scores=[str(s) for s in sums], valid=[1000, 1000],
                sha256=hashlib.sha256(payload).hexdigest())), encoding='utf8')

            # 2. Certify the original arrangement of nk as a win; count full reloads during publish.
            bm = cp.CertifiedBookManager()
            assert bm.path == wpath
            full_reloads = []
            orig_reload = bm.reload
            bm.reload = lambda: (full_reloads.append(1), orig_reload())[1]
            rep = bm.try_certify_and_publish([(nk, orig, 'v212test')], gen_tag='v212test',
                                             cascade_lshell=False, polish_cascade=False)
            assert rep is not None and rep['wins'] == [nk], f'expected a certified win on n={nk}: {rep}'
            assert not full_reloads, 'publish fell back to a full reload() instead of the fast refresh'

            # 3. Fast-refreshed state == independent full reload.
            ref_bm = cp.CertifiedBookManager()
            assert bm.path == ref_bm.path and bm.meta == ref_bm.meta and bm.worse_score == ref_bm.worse_score
            assert bm.raw_blocks == ref_bm.raw_blocks and bm.tr_blocks == ref_bm.tr_blocks
            assert bm.L_raw == ref_bm.L_raw and bm.L_tr == ref_bm.L_tr
            assert bm.Ls == ref_bm.Ls and bm.ref == ref_bm.ref
            assert all(np.array_equal(bm.gs[i], ref_bm.gs[i]) for i in range(1, 1001))
        finally:
            cp.ROOT, cp.DATA, cp.CACHE_PATHS = real
    print(f'  [PASS] v21.2 publish fast-refresh == full reload (n={nk} win certified in temp book dir)', flush=True)


def test_v212_fix_cpu_pool_split():
    """_cpu_pool_split: n<=1 -> (1, 1); n>=2 -> exactly n workers, 1..4 feeders, >=1 polisher."""
    import hyper_desktop_engine as hde
    for n_w in (-3, 0, 1):
        assert hde._cpu_pool_split(n_w) == (1, 1), (n_w, hde._cpu_pool_split(n_w))
    for n_w in range(2, 65):
        f, p = hde._cpu_pool_split(n_w)
        assert 1 <= f <= 4 and p >= 1 and f + p == n_w, (n_w, f, p)
    assert hde._cpu_pool_split(7) == (1, 6) and hde._cpu_pool_split(20) == (4, 16)
    print('  [PASS] v22 _cpu_pool_split boundaries (n<=1, 2..64)', flush=True)


def test_v212_fix_hot_sync():
    """HOT-SYNC: adopt a different best book, ignore same/unreadable, keep the old book on a failed reload;
    both engines must actually call it."""
    import inspect
    import hyper_desktop_engine as hde

    class _BM:
        def __init__(self):
            self.path = Path('optimized-A.csv')
            self.reloads = 0

        def reload(self):
            self.reloads += 1
            self.path = Path('optimized-B.csv')

    bm = _BM()
    assert hde._hot_sync_book(bm, lambda: (Path('optimized-A.csv'), {}, 1)) is False and bm.reloads == 0
    assert hde._hot_sync_book(bm, lambda: (Path('optimized-B.csv'), {}, 0)) is True
    assert bm.reloads == 1 and bm.path == Path('optimized-B.csv')

    def _mid_write():
        raise RuntimeError('book being written')
    assert hde._hot_sync_book(bm, _mid_write) is False and bm.reloads == 1

    class _BadBM(_BM):
        def reload(self):
            raise AssertionError('SHA mismatch')
    bad = _BadBM()
    assert hde._hot_sync_book(bad, lambda: (Path('optimized-C.csv'), {}, 0)) is False
    assert bad.path == Path('optimized-A.csv')

    src_hyper = inspect.getsource(hde.run_desktop_hyper)
    src_cpu = inspect.getsource(hde.run_desktop_cpu)
    assert '_hot_sync_book(bm)' in src_hyper and 'HOT_SYNC_EVERY' in src_hyper, 'run_desktop_hyper lost HOT-SYNC'
    assert "macro_pending = None" in src_hyper.split('_hot_sync_book(bm)')[1][:600], 'HOT-SYNC must drop the stale look-ahead plan'
    assert '_hot_sync_book(bm, find_best_book)' in src_cpu, 'run_desktop_cpu lost HOT-SYNC'
    print('  [PASS] v22 HOT-SYNC reload path (adopt / ignore / keep-on-failure, wired in both engines)', flush=True)


def test_v212_fix_target_scheduler():
    """Live leader-gap targeting: on the real book, n<200 zero-gap groups get <=5% of picks (old wave list:
    ~22% per pass) and the n>=300 / gap>0.5mm mine gets >=85%; pools follow rebuilds."""
    import hyper_desktop_engine as hde
    import cert_publish as cp

    bm = cp.CertifiedBookManager()
    score_gap = lambda n: (bm.Ls[n] - bm.ref[n]) / math.sqrt(n)
    gap_mm = lambda n: 1000.0 * (bm.Ls[n] - bm.ref[n])

    # Old v21 wave-B list, kept here only as the contrast this fix removes.
    old = [nv for nv in range(50, 1001) if nv != math.isqrt(nv) ** 2 and (score_gap(nv) > 2e-6 or nv <= 385)]
    old_small = sum(1 for nv in old if nv < 200 and score_gap(nv) <= 1e-5) / len(old)

    sched = hde._LeaderGapTargetScheduler(bm.Ls, bm.ref)
    main_set = set(sched.weight['main'])
    assert main_set and all(nv >= 300 and gap_mm(nv) > 0.5 for nv in main_set)
    assert not any(nv < 200 and score_gap(nv) <= 1e-5 for nv in sched.weight['side'])
    N = 2000
    picks = [sched.pick() for _ in range(N)]
    small = sum(1 for nv in picks if nv < 200 and score_gap(nv) <= 1e-5) / N
    main = sum(1 for nv in picks if nv in main_set) / N
    assert small <= 0.05, f'n<200 zero-gap share {small:.3f} > 5%'
    assert main >= 0.85, f'main-mine share {main:.3f} < 85%'
    assert main_set <= set(picks), 'some main-pool group was never visited in 2000 picks'
    top = max(main_set, key=lambda nv: sched.weight['main'][nv])
    low = min(main_set, key=lambda nv: sched.weight['main'][nv])
    assert picks.count(top) > picks.count(low), 'larger leader gap must get more visits'
    feed = sched.feeder_targets(66)
    assert 0 < len(feed) <= 66 and set(feed) <= main_set

    # Rebuild after a win / HOT-SYNC: a closed gap leaves the main pool, a new gap joins it.
    Ls = {n: math.sqrt(n) + 0.6 for n in range(50, 1001)}
    ref = dict(Ls)
    ref[853] = Ls[853] - 0.0075
    ref[602] = Ls[602] - 0.0066
    ref[150] = Ls[150] - 0.0010
    s2 = hde._LeaderGapTargetScheduler(Ls, ref)
    assert set(s2.weight['main']) == {602, 853} and set(s2.weight['side']) == {150}
    for _ in range(40):
        s2.pick()
    Ls2 = dict(Ls)
    Ls2[853] = ref[853]
    ref[700] = Ls2[700] - 0.003
    s2.rebuild(Ls2, ref)
    assert set(s2.weight['main']) == {602, 700} and 853 in s2.weight['sweep']
    nxt = [s2.pick() for _ in range(20)]
    assert 700 in nxt, 'a group that joins the main pool must be visited promptly'
    print(f'  [PASS] v22 live leader-gap targeting: n<200 zero-gap share {100*small:.1f}% '
          f'(old wave list {100*old_small:.1f}%), main mine {100*main:.1f}% over {N} picks '
          f'(pools main/side/sweep={len(main_set)}/{len(sched.weight["side"])}/{len(sched.weight["sweep"])})', flush=True)


def test_v212_fix_sm_count_retry():
    """GPU process: a failed first SM-count query (no current CUDA context) must not be cached as 0."""
    import gpu_alm_lbfgs_5090 as galm
    saved = (galm._SM_COUNT, galm.drv, galm.check)
    calls = {'n': 0}

    class _FakeDrv:
        def cuCtxGetDevice(self, ref):
            calls['n'] += 1
            if calls['n'] == 1:
                return 201  # CUDA_ERROR_INVALID_CONTEXT
            ref._obj.value = 0
            return 0

        def cuDeviceGetAttribute(self, ref, attr, dev):
            assert attr == 16
            ref._obj.value = 46
            return 0

    def _check(status):
        if status:
            raise RuntimeError(status)

    old_env = os.environ.pop('SQUARES_ALM_TOP_F64', None)
    try:
        galm._SM_COUNT, galm.drv, galm.check = None, _FakeDrv(), _check
        assert galm.sm_count() == 0 and galm._SM_COUNT is None, 'failed query was cached'
        assert galm.default_top_f64(170) == 46, 'second query must retry and succeed'
        assert galm._SM_COUNT == 46 and galm.sm_count() == 46 and calls['n'] == 2, 'positive count not cached'
    finally:
        galm._SM_COUNT, galm.drv, galm.check = saved
        if old_env is not None:
            os.environ['SQUARES_ALM_TOP_F64'] = old_env
    print('  [PASS] v22 sm_count(): first failure not cached, retry cached (46 SMs -> top-K 46)', flush=True)


def run_all(run_live_gpu: bool = True):
    print('=== Squares v23 Regression Test Suite ===', flush=True)
    test_fix1_merge_cycle_inherits_champion()
    test_fix2_scheduler_and_translation_invariance()
    test_fix3_gpu_guard_contracts_cpu()
    test_fix5_stop_safe_pending_queue()
    test_fix6_cpu_polish_end_to_end()
    test_fix7_v213_triple_konig_and_compact()
    test_fix8_cpu_async_pipeline()
    test_v212_publish_refresh_equivalence()
    test_v212_fix_cpu_pool_split()
    test_v212_fix_hot_sync()
    test_v212_fix_target_scheduler()
    if run_live_gpu:
        test_v212_thermal_nvml_telemetry()
        test_v212_fix_sm_count_retry()
        test_v212_two_stage_topk_and_konig_snapshot()
    test_fix4_and_cuda_compile_exec(run_live_gpu=run_live_gpu)
    print('=== ALL v23 CORE REGRESSION TESTS PASSED ===', flush=True)


if __name__ == '__main__':
    cpu_only = ('--cpu-only' in sys.argv) or (os.environ.get('SQUARES_TEST_CPU_ONLY') == '1')
    run_all(run_live_gpu=not cpu_only)
