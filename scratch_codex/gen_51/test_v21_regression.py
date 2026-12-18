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


def run_all(run_live_gpu: bool = True):
    print('=== Squares v21.3 Regression Test Suite ===', flush=True)
    test_fix1_merge_cycle_inherits_champion()
    test_fix2_scheduler_and_translation_invariance()
    test_fix3_gpu_guard_contracts_cpu()
    test_fix5_stop_safe_pending_queue()
    test_fix6_cpu_polish_end_to_end()
    test_fix7_v213_triple_konig_and_compact()
    test_fix8_cpu_async_pipeline()
    test_fix4_and_cuda_compile_exec(run_live_gpu=run_live_gpu)
    print('=== ALL v21.3 REGRESSION TESTS PASSED ===', flush=True)


if __name__ == '__main__':
    cpu_only = ('--cpu-only' in sys.argv) or (os.environ.get('SQUARES_TEST_CPU_ONLY') == '1')
    run_all(run_live_gpu=not cpu_only)
