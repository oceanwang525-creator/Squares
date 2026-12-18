"""Adaptive periodic search and bounded sharing of successful layouts."""
from collections import Counter, deque
import re
import os
import time
from pathlib import Path
from ff_policy import YieldPolicy

import numpy as np
from v23_periodic import periodic_donor_ids, generate_periodic
from v23_search import SearchPlan, build_seeds, parents_for


class AdaptivePlan(SearchPlan):
    def __init__(self, history=None, source=None):
        super().__init__()
        self.source = source
        self.policy = YieldPolicy(forge=bool(source))
        self.seam_gate = Counter()
        self.failed = Counter()
        self.recent = {}
        self.promoted = deque(maxlen=32)
        self.last_replay = {}
        self.seam_visits = Counter()
        self.history_visits = Counter()
        # Warm-start the search from actual screens. No proxy is treated as a win.
        if history is not None and history.is_file():
            with history.open("rb") as f:
                f.seek(max(0, history.stat().st_size - 4_000_000))
                for line in f:
                    match = re.match(rb'\[V23-(periodic|seam)\] n=(\d+) .*?polish=(\d+)', line)
                    if match:
                        nv = int(match[2])
                        if match[1] == b'periodic':
                            self.history_visits[nv] += 1
                            self.observe(nv, int(match[3]))
                        else:
                            self.seam_visits[nv] += 1
                            self.seam_gate[nv] += int(match[3])

    def observe(self, n, polished):
        self.failed[n] = 0 if polished else self.failed[n]+1

    def win(self, n, Ls, main):
        # Invert the donor list. Try promising receivers of a newly certified layout.
        receivers = sorted((m for m in main if m != n and
                            abs(Ls[m]-Ls[n]) > .9 and n in periodic_donor_ids(m, Ls, 32)),
                           key=lambda m: (-main[m], m))
        self.failed[n] = 0
        self.recent.pop(n, None)
        for m in receivers[:3]:
            if (m,n) not in self.promoted:
                self.promoted.append((m,n))

    def pick(self, targets, Ls, ref):
        self.turn += 1
        if self.turn % 4 == 0:
            while self.promoted:
                n, donor = self.promoted.popleft()
                if n in targets:
                    self.stats['propagated'] += 1
                    return 'periodic', n, donor
        # Reserve the previous replay slots for cost-aware exploration.
        if self.turn % 10 == 0:
            live = [k for k,(side,_) in self.parents.items()
                    if k in targets and Ls[k] <= side < Ls[k]+.002 and
                    self.turn - self.last_replay.get(k, -100) >= 80]
            arm = self.policy.choose(bool(live))
            if arm == 'forge':
                key = lambda k: (self.visits[arm,k], self.failed[k]<2,
                                 bool(self.seam_gate[k]), not self.seam_visits[k], -targets[k], k)
                n = min(targets,key=key)
                self.visits[arm,n] += 1
                return arm, n, None
            if arm in ('periodic','seam','cut'):
                n = min(targets,key=lambda k: (self.visits[arm,k],-targets[k],k))
                self.visits[arm,n] += 1
                return arm, n, None
            if live:
                n = min(live, key=lambda k: (self.parents[k][0]-Ls[k]) /
                        max(.0005, Ls[k]-ref.get(k,Ls[k])))
                self.last_replay[n] = self.turn
                return 'replay', n, self.parents.pop(n)[1]
        self.regular += 1
        if self.regular % 4 == 1:
            hard = [k for k in targets if self.failed[k] >= 2]
            if hard:
                n = min(hard, key=lambda k: (self.seam_visits[k], -targets[k], k))
                self.seam_visits[n] += 1
                return 'seam', n, None
        route = 'cut' if self.regular % 4 == 3 else 'periodic'
        n = min(targets, key=lambda k: (self.visits[route,k], -targets[k], k))
        self.visits[route,n] += 1
        return route, n, None

    def prepare(self, route, n, bm, elites, parent):
        if route == 'forge':
            k = int(np.ceil(np.sqrt(n)))
            s = n - (k-1)**2
            ids = {n+i for i in range(-2,4)}
            for m in (k-2,k,k+1):
                ids.update(m*m+s+i for i in (-1,0,1))
            gs = {m:bm.gs[m] for m in ids if m in bm.gs}
            Ls = {m:bm.Ls[m] for m in gs}
            parents = [bm.gs[n]] + [q for gap,q in elites.get(n,[]) if gap <= .006][:5]
            return (self.source,gs,Ls,parents), (), False
        if route not in ('periodic', 'seam'):
            return parents_for(route, n, bm, elites, parent), (), False
        if route == 'seam':
            return parents_for('periodic', n, bm, elites, None), (), False
        old = self.recent.get(n, ())
        visit = self.visits[route,n] + self.history_visits[n]
        explore = bool(old) or self.failed[n] >= 2
        ids = periodic_donor_ids(n, bm.Ls, 128)
        # Preserve the nearest six sources. Rotate the others and try tight
        # alternative structures from the donor's archive, including on retries.
        if explore and len(ids) > 6:
            # A stride coprime to the pool length avoids cycling over the same subsets.
            import math
            span = len(ids)-6
            stride = next(k for k in range(9, 10+span) if math.gcd(k,span)==1)
            offset = (stride * max(visit,1)) % span
            ids = ids[:6] + ids[6+offset:] + ids[6:6+offset]
        if parent is not None:
            ids = [parent] + [m for m in ids if m != parent]
        donors = [bm.gs[n]]
        selected = ids[:16]
        for m in (n-1, n+1, n+2):
            if m in ids and m not in selected:
                selected.append(m)
        for m in selected:
            donors.append(bm.gs[m])
            if explore and abs(bm.Ls[m]-bm.Ls[n]) > .9:
                choices = [q for gap,q in elites.get(m, []) if gap < .002]
                if choices and len(donors) < 15:
                    donors.append(choices[(visit+m) % len(choices)])
        return donors, old, explore

    def remember(self, route, n, qs, polished):
        if route == 'seam':
            self.seam_gate[n] += polished
        if route == 'periodic':
            self.observe(n, polished)
            if qs:
                # Up to two batches of centered raw seeds, before GPU jitter.
                self.recent[n] = tuple(q.astype(np.float32) for q in qs) + self.recent.get(n, ())[:12]
        self.stats[route+'_jobs'] += 1
        self.stats[route+'_seeds'] += len(qs)
        self.stats[route+'_polish'] += polished


def generate(route, n, L, donors, old, explore, seed):
    if route == 'seam':
        from v231_seam import generate_seam
        return generate_seam(n, L, donors, seconds=.85, max_seeds=8, seed=seed)
    if route == 'periodic':
        return generate_periodic(n, L, donors, seconds=1.25, max_seeds=12,
                                 seed=seed, previous=old, explore=explore)
    return build_seeds(route, n, L, donors, seed)


def polish_limit(queue, op, cascade):
    if cascade or queue < 8:
        return 4
    if op in ('equivariant_lp_dtbh', 'family_brick_melt', 'ecmc_konig_alm'):
        return 1 if queue >= 20 else 2
    return 2 if queue >= 20 else 3


def forge_source():
    default = Path(__file__).resolve().parents[2] / 'Square' / '.external' / 'familyforge'
    path = os.environ.get('SQUARES_FAMILYFORGE',str(default))
    return path if path and (Path(path)/'python/familyforge/motif_miner.py').is_file() else None


def timed_generate(route,n,L,donors,old,explore,seed):
    start = time.monotonic()
    if route == 'forge':
        from ff_py_bridge import PyBridge
        from ff_fusion import construct
        path,gs,Ls,parents = donors
        qs = construct(PyBridge(path,gs,Ls),n,L,parents,seed)
    else:
        qs = generate(route,n,L,donors,old,explore,seed)
    return qs, time.monotonic()-start
