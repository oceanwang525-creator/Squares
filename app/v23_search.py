"""Overnight geometry search. Outputs still require dual certification."""
import collections
import math
import numpy as np


class SearchPlan:
    """Visit every lagging size with both routes. Reserve every fifth slot for a close miss."""
    def __init__(self):
        self.visits = collections.Counter()
        self.stats = collections.Counter()
        self.parents = {}
        self.turn = self.regular = 0

    def offer(self, n, side, pose, L, dist):
        if not (dist >= .08 and L <= side < L + .002 and np.isfinite(pose).all()):
            return
        if n not in self.parents or side < self.parents[n][0]:
            self.parents[n] = (side, pose.copy())
            self.stats['parents'] += 1

    def pick(self, targets, Ls, ref):
        self.turn += 1
        if self.turn % 5 == 0:
            self.parents = {n: v for n,v in self.parents.items()
                            if n in targets and Ls[n] <= v[0] < Ls[n] + .002}
            if self.parents:
                n = min(self.parents, key=lambda k: (self.parents[k][0]-Ls[k]) /
                        max(.0005, Ls[k]-ref.get(k,Ls[k])))
                return 'replay', n, self.parents.pop(n)[1]
        route = ('periodic', 'cut')[self.regular % 2]
        self.regular += 1
        n = min(targets, key=lambda k: (self.visits[route,k], -(Ls[k]-ref.get(k,Ls[k]))/math.sqrt(k), k))
        self.visits[route,n] += 1
        return route, n, None


def parents_for(route, n, bm, elites, replay):
    if route == 'periodic':
        from v23_periodic import periodic_donor_ids
        return [bm.gs[n]] + [bm.gs[m] for m in periodic_donor_ids(n, bm.Ls)]
    k = math.isqrt(n)
    donors = [bm.gs[n]] if replay is None else [replay, bm.gs[n]]
    donors += [bm.gs[m] for m in (n+1,n+2,n-1,n-2,n-2*k+1,n+2*k+1) if m in bm.gs]
    return donors + [q for _,q in elites.get(n, [])[:3]]


def build_seeds(route, n, L, donors, seed):
    if route == 'periodic':
        from v23_periodic import generate_periodic
        return generate_periodic(n, L, donors, seconds=1.2, max_seeds=12, seed=seed)
    from v23_cut import generate_cut_seeds
    qs = generate_cut_seeds(n, L, donors, seconds=.45, max_seeds=8, seed=seed)
    if route == 'replay':
        qs.append(donors[0])
    return qs


def shortlist(top, L, limit=2):
    # Give a distant basin a chance even if a clone of the current leader ranks first.
    keep = [r for r in top if r[2] < L + (.0035 if r[3] >= .08 else .00065)]
    return sorted(keep, key=lambda r: (r[2] >= L, r[3] < .08, r[2]))[:limit]
