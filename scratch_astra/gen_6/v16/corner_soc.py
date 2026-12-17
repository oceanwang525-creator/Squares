"""v14 opt-in, bounded, deterministic corner SOC. No scheduling or state mutation."""
import os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
# When imported by run.py the pinned paths are already present.
if (ROOT / '.public-merge-inputs').is_dir():
    sys.path[:0] = [str(ROOT / '.public-merge-inputs'), str(ROOT),
                    str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import argparse, csv, hashlib, io, json, time, uuid, warnings
from decimal import Decimal as D
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from family_bricks import rect_bbox, sat_max_overlap
from sqp_ipm_polish import _select_active_constraints, _eval_g_J_H
from score_union import header, judge, split, transport

MARGIN = D('1e-9')


def _box(p):
    q, w, h = rect_bbox(p)
    q[:, 2] = (q[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return q, max(w, h)


def _step(p, side, radius, restore=False, time_limit=None):
    """Unit-box linear predictor with a Lagrangian curvature screen."""
    n = len(p)
    z = np.r_[p.ravel(), 0., 0., side]
    contacts = _select_active_constraints(p, 0., 0., side, gap_cut=.01)
    g, J, _ = _eval_g_J_H(z, n, contacts, 0., 0., False)
    cost = np.zeros_like(z)
    cost[-1] = 1.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
        options={'threads': 1, 'primal_feasibility_tolerance': 1e-9,
                 'dual_feasibility_tolerance': 1e-9}
        if time_limit is not None:
            options['time_limit'] = time_limit
        lp = linprog(cost, -J, g / radius, bounds=(-1., 1.), method='highs-ds',
                     options=options)
    if not lp.success or not np.isfinite(lp.x).all():
        return None
    d = lp.x * radius
    if not restore:
        # For g>=0, Lagrangian Hessian is -sum(lambda_i*g_i''), lambda>=0.
        lambdas = -lp.ineqlin.marginals
        _, _, H = _eval_g_J_H(z, n, contacts, 0., 0., False, lam=lambdas)
        predicted = -lp.fun * radius - .5 * d @ (H.tocsr() @ d)
        if not np.isfinite(predicted) or predicted < 1e-12:
            return None
    return d[:-3].reshape(n, 3)


def _clearance(p):
    q, _ = _box(p)
    ov = max(0., sat_max_overlap(q))
    if ov >= .1:
        raise ValueError('SOC candidate outside local restoration regime')
    q[:, :2] *= (1. + 4e-14) / (1. - ov)
    return _box(q)


def corner_soc(p, steps=12, cancelled=lambda: False):
    """Return a new (x,y,angle[radians]) array or None; input is never modified.

    Designed for already-feasible square incumbents. No time-dependent term or
    acceptance based on predicted objective, and no certification implicit here.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not 1 <= len(p) <= 1000 or not np.isfinite(p).all():
        raise ValueError('expected finite n x 3 with n=1..1000')
    if type(steps) is not int or not 1 <= steps <= 48:
        raise ValueError('steps must be 1..48')
    if sat_max_overlap(p) > 1e-8:
        raise ValueError('start from a feasible incumbent')
    p, side = _box(p)
    initial, radius = side, .0002
    if len(p) == 1 or side <= np.sqrt(len(p)) + 1e-9:
        return None
    for _ in range(steps):
        if cancelled():
            return None
        direction = _step(p, side, radius)
        accepted = False
        if direction is not None:
            for rate in (1., .375, .125):
                q, trial = _box(p + rate * direction)
                for _ in range(4):
                    if cancelled():
                        return None
                    ov = max(0., sat_max_overlap(q))
                    if ov < 5e-14:
                        break
                    correction = _step(q, trial, max(8e-9, 4.*ov), restore=True)
                    if correction is None:
                        break
                    q, trial = _box(q + correction)
                # A failed restore can diverge: reject only this rate, not the group.
                if sat_max_overlap(q) >= .1:
                    continue
                q, trial = _clearance(q)
                if trial < side - 1e-12 and sat_max_overlap(q) < 0.:
                    gain = side - trial
                    p, side = q, trial
                    radius = min(.009, radius * 2.2 * rate)
                    accepted = True
                    break
        if not accepted:
            radius *= .1
        if radius < 2e-7 or (accepted and gain < 4e-11):
            break
    if side >= initial - float(MARGIN):
        return None
    q, side = _clearance(p)
    return q if side < initial - float(MARGIN) and sat_max_overlap(q) < 0. else None


def _serialize(q):
    n = len(q)
    if q.shape != (n, 3) or not np.isfinite(q).all():
        raise ValueError('invalid candidate array')
    return header + ''.join('%d,%d,%d,%s,%s,%s\n' %
        (n*(n-1)//2+i, n, i, repr(float(x)), repr(float(y)), repr(float(a)))
        for i, (x, y, a) in enumerate(q))


def _certify(base, n, q):
    """Verify both modes against the *same* full-file baseline, no writes."""
    if q.shape != (n, 3):
        raise ValueError('candidate length mismatch')
    raw = _serialize(q)
    blocks = base[0].copy()
    blocks[n-1] = raw
    full = split(transport(header + ''.join(b[len(header):] for b in blocks)))
    if any(x != y for i, (x, y) in enumerate(zip(full, base[1]), 1) if i != n):
        raise RuntimeError('transport altered unrelated groups')
    before = [judge((n, b[n-1]))[1] for b in base]
    after = [judge((n, b))[1] for b in (raw, transport(raw), full[n-1])]
    if any(s is None or not D(s).is_finite() for s in before):
        raise RuntimeError('uncertified incumbent')
    if any(s is None or not D(s).is_finite() for s in after):
        return None
    old, new = list(map(D, before)), list(map(D, after))
    if not (new[0] < old[0]-MARGIN and max(new[1:]) < old[1]-MARGIN):
        return None
    return raw, {'n': n, 'old': before, 'candidate': after,
                 'score_gains': [str((old[i]-new[2*i]) / D(n).sqrt()) for i in range(2)]}


def _emit(folder, n, raw, algorithm='soc14'):
    payload = raw.encode('utf8')
    tag = hashlib.sha256(payload).hexdigest()[:24]
    out = folder / f'eligible-cycle-astra-{algorithm}-{tag}-{n}.csv'
    if out.exists():
        if out.read_bytes() != payload:
            raise RuntimeError('digest collision')
        return out
    tmp = folder / f'.soc14-{uuid.uuid4().hex}.tmp'
    try:
        with tmp.open('xb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    if out.read_bytes() != payload:
        raise RuntimeError('candidate readback failed')
    return out


def run_soc(path, current_best, args):
    """Called only after run.py verifies path and acquires its exclusive lock."""
    parser = argparse.ArgumentParser(prog='run.py soc', allow_abbrev=False)
    parser.add_argument('targets', type=int, nargs='+')
    parser.add_argument('--steps', type=int, choices=range(1, 49))
    parser.add_argument('--solver', choices=('ds','ipm','seam'), default='ds',
                        help='v14 default DS, v15 opt-in sparse IPM, or v16 opt-in seam reinsertion (CPU only)')
    parser.add_argument('--budget', type=float, default=None,
                        help='per-group search seconds for ipm/seam (default 18; excludes official cert)')
    parser.add_argument('--publish', action='store_true', help='atomically queue certified improvements')
    opts = parser.parse_args(args)
    if opts.budget is not None and (opts.solver == 'ds' or not 0.1 <= opts.budget <= 180.):
        parser.error('--budget requires --solver ipm or seam and 0.1..180 seconds')
    steps = opts.steps if opts.steps is not None else (8 if opts.solver=='ipm' else 12)
    if opts.solver=='ipm':
        from corner_soc_sparse import run_sparse_soc
    elif opts.solver=='seam':
        from corner_seam import run_seam
    if not 1 <= len(opts.targets) <= 32 or any(not 1 <= n <= 1000 for n in opts.targets):
        parser.error('supply 1..32 targets, each in 1..1000')
    root = path.parent
    def halted():
        return (root / 'STOP.txt').exists() or (root / 'app/solver.pid').exists()
    if halted():
        raise RuntimeError('SOC is foreground-only; active solver marker or STOP present')
    meta = json.loads(path.with_suffix('.json').read_bytes())
    payload = path.read_bytes()
    if (meta.get('valid') != [1000,1000] or hashlib.sha256(payload).hexdigest() != meta['sha256']
            or path != current_best()):
        raise RuntimeError('baseline changed or incomplete')
    text = payload.decode('utf8')
    base = split(text), split(transport(text))
    label = {'ds':'v14 corner SOC:', 'ipm':'v15 sparse IPM corner SOC:',
             'seam':'v16 seam reinsertion:'}[opts.solver]
    print(label, path.name, 'publish=' + str(opts.publish), flush=True)
    for n in dict.fromkeys(opts.targets):
        if halted():
            break
        start = time.monotonic()
        rows = csv.DictReader(io.StringIO(base[0][n-1]))
        q = np.array([[float(r[k]) for k in ('x', 'y', 'angle')] for r in rows])
        if q.shape != (n, 3):
            raise RuntimeError('baseline group mismatch')
        metrics={}
        if opts.solver=='ipm':
            q=run_sparse_soc(q,steps=steps,cancelled=halted,budget=18. if opts.budget is None else opts.budget,trace=metrics)
        elif opts.solver=='seam':
            q=run_seam(q,steps=steps,cancelled=halted,budget=18. if opts.budget is None else opts.budget,trace=metrics)
        else:
            q=corner_soc(q,steps,halted)
        if metrics:
            print({'ipm':'sparse IPM search','seam':'seam search'}[opts.solver],n,json.dumps(metrics),flush=True)
        if opts.solver=='seam' and halted():
            break
        win = _certify(base, n, q) if q is not None else None
        if win is None:
            print('soc', n, 'no certified gain', round(time.monotonic()-start, 3), flush=True)
            continue
        raw, report = win
        if (halted() or current_best() != path or hashlib.sha256(path.read_bytes()).hexdigest()
                != meta['sha256'] or json.loads(path.with_suffix('.json').read_bytes()) != meta):
            raise RuntimeError('stale provisional SOC result; rerun against latest')
        if opts.publish:
            algo={'ds':'soc14','ipm':'soc15ipm','seam':'seam16'}[opts.solver]
            report['queued'] = _emit(root / '.public-merge-inputs', n, raw, algo).name
        report['seconds'] = round(time.monotonic()-start, 3)
        print(json.dumps(report), flush=True)
