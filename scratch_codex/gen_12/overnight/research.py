"""One-core Gen12 offline search. Writes only its own state; no production writes."""
import os
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import argparse
import ctypes
import hashlib
import importlib
import json
import math
import msvcrt
import threading
import time
import traceback
import zipfile
import warnings
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEN = HERE.parent
DATA = ROOT / '.public-merge-inputs'
sys.path[:0] = list(map(str, (DATA, ROOT, ROOT/'.cert-runtime', ROOT/'.optimization-deps')))
STOPS = (ROOT/'STOP_CODEX.txt', HERE/'STOP_CODEX.txt')
FOCUS = (401, 636, 804, 499, 303, 341, 582, 602, 530, 853, 585, 449, 758, 989)
GOAL = Decimal('22.05')


def isolate():
    # All native threads share one low-priority logical processor, even if a library
    # ignores its thread-count setting. Do not change affinity of another process.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    handle = ctypes.c_void_p(-1)
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(mask), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    idx = mask.value.bit_length()-1
    if not kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(1 << idx)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetPriorityClass(handle, 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())
    return idx


def libraries():
    global np, cKDTree, sat_max_overlap, _box, _certify, _precision_clearance
    global run_sparse_soc, TopoNiche, analyze, surgery, paired_fault_seed, relax
    global quality, _alm_prepolish, split, transport, same_geometry
    import numpy as np
    from scipy.optimize import linprog, OptimizeWarning
    from scipy.spatial import cKDTree
    # This must be the process's first HiGHS LP.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        warm = linprog([1.], A_ub=[[-1.]], b_ub=[-1.], method='highs-ipm',
                       options={'threads': 1, 'time_limit': 2.})
    if not warm.success:
        raise RuntimeError('single-thread HiGHS initialization failed')
    from corner_soc import _box, _certify, sat_max_overlap
    from corner_soc_sparse import run_sparse_soc, _precision_clearance
    from topo_niche import TopoNiche
    from backbone_mincut import analyze
    from backbone_surgery import propose as surgery
    from fullspan_fault_slip import paired_fault_seed, relax, quality
    from long_ipm import _alm_prepolish
    from score_union import split, transport
    from d4_cooldown import same_geometry


def write(path, payload):
    tmp = path.with_suffix(path.suffix + '.tmp')
    if isinstance(payload, dict):
        payload = (json.dumps(payload, indent=2, allow_nan=False) + '\n').encode()
    with tmp.open('wb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def record(kind, **values):
    line = json.dumps(dict(ts=time.time(), kind=kind, **values), allow_nan=False)
    with (OUT/'events.jsonl').open('a', encoding='utf-8') as f:
        f.write(line + '\n')
    if kind != 'trial':
        print(line, flush=True)


def reason():
    if any(p.is_file() for p in STOPS):
        return 'STOP_CODEX'
    if time.monotonic() >= END or time.time() >= state['deadline']:
        return 'deadline'
    return None


def cancelled():
    return bool(reason())


def watch():
    # At most 15 seconds' cleanup for a blocked native call. No external PID kills.
    while not cancelled():
        time.sleep(.5)
    time.sleep(15)
    os._exit(75)


def checkpoint(status):
    state.update(status=status, updated=time.time(), elapsed_seconds=round(time.time()-state['started'], 2))
    write(OUT/'checkpoint.json', state)


def center(x):
    q = np.array(x, dtype=float, copy=True)
    if q.ndim != 2 or q.shape[1] != 3 or not 2 <= len(q) <= 1000 or not np.isfinite(q).all():
        raise ValueError('bad square array')
    q[:, 2] = (q[:, 2] + np.pi/4) % (np.pi/2) - np.pi/4
    r = .5*(np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))[:, None]
    xy = q[:, :2]
    lo, hi = (xy-r).min(0), (xy+r).max(0)
    xy -= .5*(lo+hi)
    return q, float((hi-lo).max())


class Book:
    """Use only hashed [1000,1000] books. Keep the full transport lazy."""
    def __init__(self):
        self.score = Decimal('Infinity')
        self.ref = json.loads((DATA/'leader_ref.json').read_text(encoding='utf8'))
        self.refresh()

    def refresh(self):
        choices = []
        for f in ROOT.glob('optimized-*.json'):
            try:
                m = json.loads(f.read_text(encoding='utf8'))
                score = max(map(Decimal, m['scores']))
                if len(m['scores']) == 2 and m['valid'] == [1000, 1000] and score < self.score:
                    choices.append((score, f.with_suffix('.csv'), m['sha256']))
            except (FileNotFoundError, KeyError, ValueError, ArithmeticError):
                continue  # production may be finalizing a file
        for score, f, digest in sorted(choices):
            if not f.is_file():
                continue
            raw = f.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                continue
            self.raw = split(raw.decode('utf8'))
            self.base = None
            self.score, self.digest, self.name = score, digest, f.name
            self.groups = {}
            state.update(book=self.name, book_sha256=digest, score=str(score))
            record('book', book=self.name, sha256=digest, score=str(score))
            break
        if not self.score.is_finite():
            raise ValueError('no intact baseline book')
        self.next_check = time.monotonic() + 300.

    def get(self, n):
        if n not in self.groups:
            lines = self.raw[n-1].splitlines()[1:]
            q = np.array([row.split(',')[3:] for row in lines], dtype=float)
            if q.shape != (n, 3):
                raise ValueError('incomplete group')
            self.groups[n] = center(q)
        return self.groups[n]

    def certify(self, n, q):
        if self.base is None:
            header = self.raw[0].splitlines(True)[0]
            self.base = (self.raw, split(transport(header + ''.join(g[len(header):] for g in self.raw))))
        return _certify(self.base, n, q, margin='0')


def staged(module):
    # All optional modules are explicitly named siblings, not discovered plugins.
    if not GEN.joinpath(*module.split('.')).with_suffix('.py').is_file():
        return None
    return importlib.import_module('scratch_codex.gen_12.'+module)


def read_seed(path, n, k, *, legacy=None):
    if legacy:
        allowed = ((ROOT/'scratch_astra'/'gen_9'), (ROOT/'scratch_astra'/'gen_10'),
                   (ROOT/'scratch_astra'/'gen_11'), DATA/'experimental-stepping-stones')
    else:
        allowed = (GEN,)
    if (path.suffix != '.npz' or path.is_symlink() or path.stat().st_size > 8_000_000
            or not any(path.resolve().is_relative_to(p) for p in allowed)):
        raise ValueError('unexpected seed path')
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > 24_000_000:
            raise ValueError('oversized candidate')
    with np.load(path, allow_pickle=False) as z:
        q = z[legacy] if legacy else (z['Q'] if 'Q' in z else z['q'])
        if q.ndim == 3 and len(q):
            q = q[k % len(q)]
        if q.shape != (n, 3):
            raise ValueError('mismatched group')
        return center(q)[0]


def proposed(q, L, target, phase, mode, report):
    n = len(q)
    legacy = GEN/'sqp'/'legacy.json'
    if mode == 'legacy' and legacy.is_file():
        rows = [v for v in json.loads(legacy.read_text(encoding='utf8')) if int(v['n']) == n
                and v['key'] in ('Q', 'q') and float(v['d4']) > .04]
        if rows:
            v = rows[(phase//6) % len(rows)]
            rel = Path(v['path'])
            if rel.drive or rel.root or '..' in rel.parts or ':' in str(rel):
                raise ValueError('unsafe legacy reference')
            z = read_seed(ROOT/rel, n, int(v['index']), legacy=v['key'])
            report['source'] = str(rel)
            return z, 'legacy'
    if mode in ('blueprint', 'joint', 'window'):
        glob = {'blueprint': f'blueprint/seed-{n}-*.npz',
                'joint': f'joint/joint-{n}.npz', 'window': f'window/seam-{n}-*.npz'}[mode]
        seeds = sorted(GEN.glob(glob))
        if seeds and (mode == 'blueprint' or (phase//6) % 3 == 0):
            path = seeds[(phase//6) % len(seeds)]
            z = read_seed(path, n, phase//6 // len(seeds))
            report['source'] = path.name
            return z, mode+'-file'
    if mode == 'joint':
        module = staged('joint.joint_xy_arch_collapse')
        if module:
            moves = module.propose(q.copy(), target, limit=4, phase=phase, relax_steps=70)
            if moves:
                return moves[phase % len(moves)][0], 'joint'
    if mode == 'window':
        module = staged('window.seam_window_repack')
        if module:
            move = module.generate(q.copy(), L, seed=phase, delta=L-target, budget=3., cancelled=cancelled)
            if move is not None:
                return move[0], 'window'
    return None


def construct(q, L, target, phase, mode, report):
    try:
        candidate = proposed(q, L, target, phase, mode, report)
        if candidate is not None:
            return candidate
    except (ValueError, ImportError, RuntimeError, TypeError, KeyError, FileNotFoundError) as e:
        report['stage_fallback'] = str(e)[:140]
    if cancelled():
        return None
    b = analyze(q, budget=1.5, cancelled=cancelled)
    if b is not None:
        report['connected'] = list(b.connected)
        report['cuts'] = [len(b.cut_x), len(b.cut_y)]
        if mode != 'fault':
            moves = surgery(q, target, b, limit=6, phase=phase)
            if moves:
                good = [v for v in moves if not any(v[2]['survives'])]
                if good:
                    z, _, meta = good[phase % len(good)]
                    report['path'] = meta['path']
                    return z, 'cut-to-pocket'
    if not cancelled():
        pair = paired_fault_seed(q, target, seed=phase, backbone=b)
        if pair is not None:
            return pair[0], 'paired-fault'
    return None


def solve(seed, target, L, report, smoke):
    q, _ = center(seed)
    peak, energy = quality(q, target)
    report.update(peak=peak, energy=energy)
    if peak > .001:
        q = relax(q, target, steps=60 if smoke else 360)
    peak, energy = quality(q, target)
    report.update(peak_relaxed=peak, energy_relaxed=energy)
    if cancelled() or peak > .015:
        return None
    # Variable angles at fixed target, then defect-tolerant SQP. The last
    # feasible comparison uses a new SAT calculation, not the solver's trace.
    try:
        mod = staged('sqp.infeasible_corner_sqp')
        if mod:
            trace = {}
            trial = mod.solve_infeasible_sqp(q.copy(), target, steps=4 if smoke else 32,
                                            budget=2. if smoke else 23., max_rad=.002,
                                            initial_radius=.001, finish=True,
                                            trace=trace, cancelled=cancelled)
            report['sqp'] = {key: trace[key] for key in ('accepted', 'status', 'elapsed', 'steps', 'feasible', 'peak', 'L')
                             if key in trace and isinstance(trace[key], (int, str, float))}
            if trial is not None:
                z, _ = center(trial)
                if len(z) == len(q) and (trace.get('feasible') or quality(z, target)[1] <= energy*1.005):
                    q = z
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError) as e:
        report['sqp_fallback'] = str(e)[:160]
    if cancelled():
        return None
    if sat_max_overlap(q) > 1e-10 or 'sqp' not in report:
        recovered = _alm_prepolish(q, target, outer_iters=4 if smoke else 12,
                                  inner_iters=70 if smoke else 150)
        report['alm'] = recovered is not None
        if recovered is not None and sat_max_overlap(recovered) < 1e-8:
            # ALM sometimes inflates a viable start unnecessarily.
            if sat_max_overlap(q) > 1e-8 or center(recovered)[1] < center(q)[1]:
                q = recovered
    report['peak_final'] = quality(q, target)[0]
    if cancelled() or sat_max_overlap(q) > .0001:
        return None
    q, side = _precision_clearance(q)
    report['side_before_soc'] = float(side)
    if side-L > .004:
        return None
    trace = {}
    polished = run_sparse_soc(q, steps=3 if smoke else 28, budget=2. if smoke else 22.,
                              initial_radius=.00035, max_rad=.001, finish=True,
                              cancelled=cancelled, trace=trace)
    report['soc_accepted'] = int(trace.get('accepted', 0))
    if polished is not None:
        q = polished
    return center(q)


def d4(q, incumbent):
    # Bidirectional bottleneck NN across the same transform. Within .04,
    # centers separated by 1 imply a unique perfect matching.
    tree = cKDTree(incumbent[:, :2])
    dist = math.inf
    for swap in (1, -1):
        for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            p = q[:, :2][:, ::swap] * signs
            a = float(tree.query(p)[0].max())
            if a < dist:
                dist = min(dist, max(a, float(cKDTree(p).query(incumbent[:, :2])[0].max())))
    return dist


def review(q, side, incumbent, L, book, phase, report):
    n = len(q)
    report.update(side=side, deficit=side-L)
    if sat_max_overlap(q) > 1e-12 or cancelled():
        return 'infeasible'
    if side < L + 2e-14:
        proof = book.certify(n, q)
        if proof is not None:
            raw, cert = proof
            payload = raw.encode('utf-8')
            sha = hashlib.sha256(payload).hexdigest()
            report['sha256'] = sha
            dest = OUT/'wins'/f'gen12-{n}-{sha[:16]}.csv'
            if dest.is_file():
                return 'duplicate-win'
            # Only the coordinator may publish or merge this local candidate.
            write(dest.with_suffix('.json'), dict(cert, book=book.name, book_sha256=book.digest,
                                                  sha256=sha, algorithm=report['op'], phase=phase))
            write(dest, payload)
            record('candidate', file=dest.name, **cert)
            return 'strict'
    if side-L >= .00060:
        return 'deficit'
    report['d4'] = d4(q, incumbent)
    if report['d4'] <= .04:
        return 'same-basin'
    # Store at most three geometrically diverse, feasible research parents
    # per board. These are NOT certification or score claim artifacts.
    slots = [OUT/'near'/f'near-{n}-{i}.npz' for i in range(3)]
    choices = []
    for path in slots:
        if not path.is_file():
            choices.append((math.inf, path))
            continue
        old, old_side = center(read_seed(path, n, 0))
        if same_geometry(old, q):
            if old_side-side < 1e-10:
                return 'clone'
            choices = [(old_side, path)]
            break
        choices.append((old_side, path))
    worst, dest = max(choices)
    if side >= worst:
        return 'crowded'
    tmp = dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, Q=q, L=side, deficit=side-L, d4=report['d4'],
                            phase=phase, certified=False, book_sha256=book.digest)
    os.replace(tmp, dest)
    report['file'] = dest.name
    return 'near'


def trial(n, phase, mode, bank, book, report, smoke):
    incumbent, L = book.get(n)
    q = incumbent.copy()
    samples = bank.sample(n, L, phase=phase, limit=1, inc_arr=q)
    report.update(L=L, parent='incumbent')
    if samples:
        q, _, meta = samples[0]
        report['parent'] = meta['tag']
    near = sorted((OUT/'near').glob(f'near-{n}-*.npz'))
    if near and (phase % 3 or not samples):
        path = near[phase % len(near)]
        child = read_seed(path, n, 0)
        if center(child)[1] < L+.00060 and sat_max_overlap(child) <= 1e-10:
            q = child
            report['parent'] = path.name
    gap = L-float(book.ref.get(str(n), L-.001))
    delta = min(max(.0005, gap*.8), (.00075, .0014, .003, .006)[phase % 4])
    target = L-delta
    report['target'] = target
    proposal = construct(q, L, target, phase, mode, report)
    if proposal is None or cancelled():
        return 'no-seed'
    seed, report['op'] = proposal
    if seed.shape != (n, 3):
        raise ValueError('bad seed shape')
    if same_geometry(seed, incumbent):
        return 'duplicate-seed'
    result = solve(seed, target, L, report, smoke)
    if result is None or cancelled():
        return 'screened'
    q, side = result
    if len(q) != n:
        raise ValueError('solver changed row count')
    return review(q, side, incumbent, L, book, phase, report)


def loop(smoke):
    libraries()
    bank, book = TopoNiche(DATA), Book()
    record('ready', archive=bank.count, groups=len(bank.groups), error=bank.error,
           cpu=state['cpu'], highs_threads=1)
    # Rotate the immutable archive with high-gap groups, reusing eligible
    # locally discovered parents for the next generation, never blindly
    # polishing the incumbent. The cursor is crash-resumable.
    ranked = sorted(range(20, 1001),
                    key=lambda n: (book.get(n)[1] - book.ref.get(str(n), 50.))/math.sqrt(n),
                    reverse=True)
    roster = list(dict.fromkeys([*FOCUS, *bank.groups, *ranked[:40]]))
    modes = ('joint', 'window', 'blueprint', 'cut', 'fault', 'legacy')
    if smoke:
        roster = [401, 636]
        modes = ('joint', 'window')
    state['archive'] = bank.count
    state['groups'] = len(roster)
    errors = 0
    while not cancelled():
        if time.monotonic() >= book.next_check:
            book.refresh()
        if book.score <= GOAL:
            return 'goal'
        k = state['cursor']
        if smoke and k >= 2:
            return 'smoke-done'
        phase, index = divmod(k, len(roster))
        n = roster[index]
        mode = modes[(phase + index) % len(modes)]
        state.update(generation=12+phase, n=n, mode=mode)
        checkpoint('running')
        started = time.monotonic()
        report = dict(n=n, index=k, phase=phase, mode=mode, book=book.name)
        try:
            status = trial(n, phase, mode, bank, book, report, smoke)
            errors = 0
        except (OSError, MemoryError):
            raise  # I/O and hardware faults are fatal, not retries
        except Exception:
            errors += 1
            record('exception', n=n, detail=traceback.format_exc()[-1300:])
            if errors >= 3 or smoke:
                raise
            status = 'error'
        report.update(result=status, seconds=round(time.monotonic()-started, 4))
        record('trial', **report)
        counts = state['counts']
        counts[status] = counts.get(status, 0)+1
        state.update(last=report, cursor=k+1)
        checkpoint('running')
        if (k+1) % len(roster) == 0:
            record('generation', generation=12+phase, cursor=k+1, counts=counts)
    return reason() or 'stopped'


def main():
    global END, OUT, state
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=10.)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if not 8. <= args.hours <= 12. or (args.resume and args.smoke):
        ap.error('use 8..12 hours, or --smoke without --resume')
    if any(p.is_file() for p in STOPS):
        print('STOP_CODEX present; no search launched')
        return 0
    cpu = isolate()
    OUT = HERE/('smoke' if args.smoke else 'state')
    OUT.mkdir(exist_ok=True)
    for folder in ('near', 'wins'):
        (OUT/folder).mkdir(exist_ok=True)
    with (HERE/'runner.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print('Another instance has the lock.')
            return 2
        now = time.time()
        if args.resume:
            state = json.loads((OUT/'checkpoint.json').read_text(encoding='utf8'))
            if not now < state['deadline'] <= state['started'] + 12*3600:
                raise ValueError('resume deadline expired or invalid')
        else:
            limit = 90 if args.smoke else args.hours*3600
            state = dict(started=now, deadline=now+limit, cursor=0, counts={})
        END = time.monotonic() + (state['deadline']-now)
        state.update(pid=os.getpid(), cpu=cpu)
        checkpoint('starting')
        record('start', pid=state['pid'], cpu=cpu, started=state['started'], deadline=state['deadline'], resume=args.resume, smoke=args.smoke)
        threading.Thread(target=watch, daemon=True).start()
        try:
            status = loop(args.smoke)
        except BaseException:
            checkpoint('fault')
            record('fault', detail=traceback.format_exc()[-1800:])
            raise
        checkpoint(status)
        record('exit', status=status, cursor=state['cursor'], counts=state['counts'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
