"""Self-Learner v5 (R&D #4):
- Focused 6-operator high-ROI roster (pruned 0/881 dead ops `fp64_crush_hopper` & `deep_mixed_fire`):
  1. `konig_crush`: Phase-Locked Spatial-Closure Cross-Shell SCC-König + Anisotropic-Shear FP64 Crush
  2. `memetic_konig_bhpt`: 2-Gen Iterated Phase-Locked Cross-Shell SCC-König + 4-Temp BH-PT Shear Crush
  3. `fp64_bhpt_crush`: 16x4-replica GPU Basin-Hopping Parallel Tempering FP64 Crush
  4. `fp64_keystone_crush`: Ross Wade LP-dual Force-Chain Keystone FP64 Crush
  5. `grain_flip_anneal`: Rational-Angle Grain Flip
  6. `insert1_niche`: Orthogonally Decoupled 16-Niche Void Insert (cliffs 605, 1000 & large L steps)
- Fixed dry=0 addiction trap (only real beat_Ln / real_gain resets dry!), strong starved-group coverage,
  expanded 22% frontier exploration (hunting more world-record-beating wins like n=810!)
- Zero-waste LP gate: eliminates 99%+ of 1/1412 near_dist & 4/800 beat_inc LP waste while keeping beat_Ln wide open
- Preserves existing D4-clean .elite_archive/ (462+ groups including seeded multi-author basins) and total_gain
"""
import json
import math
import os
import time
from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from topo_niche import TopoNiche
from d4_cooldown import D4Cooldown

# Keep schema 5: _load_state appends missing operator records without
# resetting learned priors or touching any v16 D4-certified elites.
SCHEMA_VERSION = 5
BRIDGE_OP = 'backbone_bridge_crush'

OPS = [
    'konig_crush',
    'memetic_konig_bhpt',
    'family_brick_melt',
    'brick_factory_synth',
    'sa_epitaxial_crush',
    'elite_bhpt_crush',
    'fp64_bhpt_crush',
    'fp64_keystone_crush',
    'insert1_niche',
    BRIDGE_OP,
]

REGIMES = ['orth_or_45', 'n_300_500', 'n_500_750', 'n_750_1000', 'n_small']

# R&D #12/#32 ROI op scheduler: regime-aware + GPU-time-share floor & ceiling (prevents cold-op monopolization!)
OP_PRIOR_SEC = 600.0
OP_MIN_SHARE = 0.065
OP_MAX_SHARE = 0.28


def _atomic_replace(src: Path, dst: Path, retries: int = 8, delay: float = 0.05):
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)

DEFAULT_PARAMS = {
    BRIDGE_OP:             {},  # fixed, validated trust schedule; no online tuning
    'konig_crush':         {'scale': 1.0, 'rad': 1.0, 'breathe': 0.034, 'delta': 1.0},
    'memetic_konig_bhpt':  {'scale': 1.0, 'rad': 1.0, 'breathe': 0.036, 'delta': 1.0},
    'family_brick_melt':   {'scale': 1.0, 'rad': 1.0, 'breathe': 0.045, 'delta': 1.0},
    'brick_factory_synth': {'scale': 1.0, 'rad': 1.0, 'breathe': 0.042, 'delta': 1.0},
    'sa_epitaxial_crush':  {'scale': 1.0, 'rad': 1.0, 'breathe': 0.038, 'delta': 1.0},
    'elite_bhpt_crush':    {'scale': 1.0, 'rad': 1.0, 'breathe': 0.036, 'delta': 1.0},
    'fp64_bhpt_crush':     {'scale': 1.0, 'rad': 1.0, 'breathe': 0.036, 'delta': 1.0},
    'fp64_keystone_crush': {'scale': 1.0, 'rad': 1.0, 'breathe': 0.032, 'delta': 1.0},
    'insert1_niche':       {'scale': 1.0, 'rad': 1.0, 'breathe': 0.042, 'delta': 1.0},
}


def get_regime(n, L, tilt):
    frac = L % 1.0
    if tilt < 5 or frac > 0.998 or (tilt < 20 and abs(frac - 0.70710678) < 1e-4):
        return 'orth_or_45'
    if n < 300:
        return 'n_small'
    if n < 500:
        return 'n_300_500'
    if n < 750:
        return 'n_500_750'
    return 'n_750_1000'


def _topo_sig(arr):
    a = ((arr[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    o = int(np.sum(np.abs(a) < 0.035))
    pt = int(np.sum(a >= 0.035))
    nt = int(np.sum(a <= -0.035))
    return (o, pt, nt) if pt >= nt else (o, nt, pt)


def _is_diff_topo(s1, s2):
    # v13 fix: require genuine orthogonal-count change >= 10 (ignores chiral (+th,-th) mirror flips at dL=0!)
    return abs(s1[0] - s2[0]) >= 10


def _center_pose(arr):
    q = np.asarray(arr, dtype=np.float64).copy()
    if len(q) == 0:
        return q
    from merge_contact_opt import geometry
    corners = q[:, None, :2] + geometry(q)[1]
    q[:, :2] -= (corners.min((0, 1)) + corners.max((0, 1))) / 2.0
    q[:, 2] = (q[:, 2] + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    return q


def _basin_dist_d4(p, q):
    if abs(p[:, 0].mean()) > 0.15 or abs(p[:, 1].mean()) > 0.15:
        p = _center_pose(p)
    if abs(q[:, 0].mean()) > 0.15 or abs(q[:, 1].mean()) > 0.15:
        q = _center_pose(q)
    best = 1e9
    tq = cKDTree(q[:, :2])
    for rot in (0, 1):
        for sx in (1, -1):
            for sy in (1, -1):
                pts = np.column_stack([sx * p[:, 1], sy * p[:, 0]]) if rot else np.column_stack([sx * p[:, 0], sy * p[:, 1]])
                d = float(tq.query(pts, k=1)[0].max())
                if d < best:
                    best = d
                    if best < 0.025:
                        return best
    return best


class SelfLearner:
    def __init__(self, root: Path, data_dir: Path):
        self.root = root
        self.data_dir = data_dir
        self.state_path = root / '.learner_state.json'
        self.elite_dir = root / '.elite_archive'
        self.elite_dir.mkdir(exist_ok=True)
        self._elite_ns = set()
        for ef in self.elite_dir.glob('n_*.npz'):
            try:
                self._elite_ns.add(int(ef.stem[2:]))
            except ValueError:
                pass
        self.leader_ref = {}
        ref_path = data_dir / 'leader_ref.json'
        if ref_path.exists():
            raw = json.loads(ref_path.read_text(encoding='utf8'))
            self.leader_ref = {int(k): float(v) for k, v in raw.items()}

        self.rng = np.random.default_rng()
        self.urgent = deque(maxlen=256)
        self.state = self._load_state()
        # Immutable, transport-verified topology parents are never written
        # into slot-0, aged out by fine polishing or serialized as learner state.
        self.topo_niche = TopoNiche(data_dir)
        self.topology_gate = D4Cooldown()
        self.bridge_groups = ()
        self._bridge_dispatch = 0
        self._bridge_position = 0
        self._last_save = time.monotonic()

    def _default_state(self):
        op_stats = {}
        for reg in REGIMES:
            op_stats[reg] = {}
            for op in OPS:
                init_dense = 0.08
                if reg == 'orth_or_45' and op == 'insert1_niche':
                    init_dense = 0.42
                elif reg == 'orth_or_45' and op == 'sa_epitaxial_crush':
                    init_dense = 0.40
                elif reg == 'orth_or_45' and op in ('konig_crush', 'memetic_konig_bhpt'):
                    init_dense = 0.22
                elif op == 'konig_crush' and reg != 'orth_or_45':
                    init_dense = 0.42
                elif op == 'memetic_konig_bhpt' and reg != 'orth_or_45':
                    init_dense = 0.40
                elif op == 'sa_epitaxial_crush' and reg != 'orth_or_45':
                    init_dense = 0.40
                elif op == 'family_brick_melt':
                    init_dense = 0.44 if reg != 'orth_or_45' else 0.36
                elif op == 'brick_factory_synth':
                    init_dense = 0.40 if reg != 'orth_or_45' else 0.32
                elif op == 'fp64_bhpt_crush' and reg != 'orth_or_45':
                    init_dense = 0.30
                elif op == 'fp64_keystone_crush' and reg != 'orth_or_45':
                    init_dense = 0.26
                op_stats[reg][op] = {
                    'trials': 0,
                    'gpu_sec': 0.0,
                    'hits': 0,
                    'novel_eps': 0,
                    'lp_sent': 0,
                    'lp_wins': 0,
                    'real_gain': 0.0,
                    'dense_ema': init_dense,
                    'gain_rate_ema': 0.0,
                }
        params = {}
        for op, d in DEFAULT_PARAMS.items():
            params[op] = {k: {'mean': float(v), 'std': max(0.15 * abs(float(v)), 0.008)} for k, v in d.items()}
        return {
            'schema_version': SCHEMA_VERSION,
            'episodes': 0,
            'total_gain': 0.0,
            'legacy_gain': 0.0,
            'varL_buckets': {
                'beat_Ln': [0, 0],
                'beat_inc': [0, 0],
                'diff_topo': [0, 0],
                'near_dist': [0, 0],
            },
            'op_stats': op_stats,
            'params': params,
            'n_stats': {},
        }

    def _load_state(self):
        if self.state_path.exists():
            try:
                st = json.loads(self.state_path.read_text(encoding='utf8'))
                old_ver = st.get('schema_version', 1)
                if old_ver < SCHEMA_VERSION:
                    base = self._default_state()
                    base['total_gain'] = float(st.get('total_gain', 0.0))
                    base['legacy_gain'] = float(st.get('total_gain', 0.0))
                    if old_ver < 3:
                        for f in self.elite_dir.glob('n_*.npz'):
                            f.unlink(missing_ok=True)
                        msg = 'purged non-D4 elites'
                    else:
                        # Keep D4-clean .elite_archive/ AND remember prior trial counts (resetting stuck dry=0 traps!)
                        for k_n, rec_old in st.get('n_stats', {}).items():
                            tr_old = int(rec_old.get('trials', 0))
                            gn_old = float(rec_old.get('real_gain', 0.0))
                            # Give heavily-visited zero-gain traps (like 449 with 535 trials!) realistic initial dry cooldown
                            init_dry = min(40, tr_old // 8) if gn_old <= 0 else 0
                            base['n_stats'][k_n] = {
                                'trials': min(tr_old, 25),
                                'dense_ema': 0.05,
                                'real_gain': gn_old,
                                'dry': init_dry,
                                'last_ep': -100,
                                'op_dry': {},
                            }
                        msg = 'preserved D4-clean elite archive + cooled stuck zero-gain traps'
                    print(f'[LEARNER] Migrated v{old_ver}->v{SCHEMA_VERSION} cleanly (gain={base["total_gain"]:.7f}, {msg})', flush=True)
                    return base
                base = self._default_state()
                for k, v in base.items():
                    if k not in st:
                        st[k] = v
                for reg in REGIMES:
                    st['op_stats'].setdefault(reg, base['op_stats'][reg])
                    for op in OPS:
                        st['op_stats'][reg].setdefault(op, base['op_stats'][reg][op])
                for op in OPS:
                    st['params'].setdefault(op, base['params'][op])
                return st
            except Exception:
                pass
        return self._default_state()

    def save(self, force=False):
        now = time.monotonic()
        if not force and now - self._last_save < 20.0:
            return
        self._last_save = now
        tmp = self.state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state, indent=1), encoding='utf8')
        _atomic_replace(tmp, self.state_path)

    def _n_rec(self, n):
        key = str(n)
        rec = self.state['n_stats'].get(key)
        if rec is None:
            rec = {
                'trials': 0,
                'dense_ema': 0.05,
                'real_gain': 0.0,
                'dry': 0,
                'last_ep': -100,
                'op_dry': {},
            }
            self.state['n_stats'][key] = rec
        return rec

    def gap_score(self, n, L):
        lb = self.leader_ref.get(n)
        if lb is None:
            return 0.0
        return max(0.0, L - lb) / math.sqrt(n)

    def eligible_ops_for(self, n, Ls, tilts):
        L = Ls[n]
        t = tilts[n]
        reg = get_regime(n, L, t)
        ops = []
        if reg == 'orth_or_45':
            if n - 1 in Ls and tilts.get(n - 1, 0) >= 20:
                ops.append('insert1_niche')
            if self.has_elites(n):
                ops.append('elite_bhpt_crush')
            if n >= 100:
                ops.append('family_brick_melt')
            ops.extend(['sa_epitaxial_crush', 'konig_crush', 'memetic_konig_bhpt'])
            return ops or ['sa_epitaxial_crush']

        # v12 6-engine roster: adds Live Autonomous GPU Brick Factory (`brick_factory_synth`)!
        if n >= 100:
            return ['konig_crush', 'family_brick_melt', 'brick_factory_synth', 'elite_bhpt_crush', 'sa_epitaxial_crush', 'memetic_konig_bhpt']
        return ['konig_crush', 'elite_bhpt_crush', 'sa_epitaxial_crush', 'memetic_konig_bhpt']

    def enqueue_causal(self, n, Ls, tilts, dL=1.0):
        """Deduplicated causal follow-up queue (v10): routes wins straight to all winning engines & refreshes neighbors."""
        def push_front(item):
            if item not in self.urgent:
                self.urgent.appendleft(item)

        def push_back(item):
            if item not in self.urgent:
                self.urgent.append(item)

        # Wake up neighborhood konig_crush freshness when n wins!
        for m in range(max(105, n - 3), min(1000, n + 3) + 1):
            rec_m = self._n_rec(m)
            rec_m['op_dry']['konig_crush'] = 0
            rec_m['op_dry']['memetic_konig_bhpt'] = 0
            rec_m['dry'] = min(rec_m['dry'], 12)

        push_front((n, 'sa_epitaxial_crush'))
        push_front((n, 'elite_bhpt_crush'))
        push_front((n, 'memetic_konig_bhpt'))
        push_front((n, 'konig_crush'))

        if dL > 0.0001:
            if n + 1 in Ls and tilts.get(n + 1, 0) < 5:
                push_back((n + 1, 'insert1_niche'))
            if n - 1 in Ls and n - 1 >= 105:
                push_back((n - 1, 'konig_crush'))
            if n + 1 in Ls and n + 1 <= 1000:
                push_back((n + 1, 'konig_crush'))
            k = int(math.floor(Ls[n]))
            n_up = n + 2 * k + 1
            if n_up <= 1000 and n_up in Ls:
                push_back((n_up, 'konig_crush'))

    def on_topo_breakthrough(self, n, Ls, tilts):
        """v10 Hot Stepping-Stone Wakeup: when a group discovers or improves a distinct-topology elite,
        immediately cool down fatigue and schedule `elite_bhpt_crush` + `konig_crush` to cash it out!
        """
        rec = self._n_rec(n)
        rec['dry'] = min(rec['dry'], 10)
        rec['op_dry']['elite_bhpt_crush'] = 0
        rec['op_dry']['konig_crush'] = 0
        if len(self.urgent) < 64 and (n, 'elite_bhpt_crush') not in self.urgent:
            self.urgent.append((n, 'elite_bhpt_crush'))

    def configure_bridge(self, groups):
        """Opt in only A/B-qualified groups backed by the verified pool."""
        pool = set(self.topo_niche.groups)
        self.bridge_groups = tuple(dict.fromkeys(
            int(n) for n in groups if 105 <= int(n) <= 1000 and int(n) in pool))
        self._bridge_dispatch = 0
        self._bridge_position = 0
        return self.bridge_groups

    def admit_topology(self, n, q, delta, inf, ref=None):
        return self.topology_gate.admit(self.state['episodes'], n, q, delta, inf, ref)

    def remember_topology(self, n, q, delta, inf, ref=None):
        self.topology_gate.remember(self.state['episodes'], n, q, delta, inf, ref)

    def select_episode(self, Ls, tilts, exclude_n=None):
        # Count dispatches, not completions, because run.py prefetches the
        # next episode before recording the current one. No double cold start.
        if self.bridge_groups:
            take = self._bridge_dispatch % 12 == 0
            self._bridge_dispatch += 1
            if take:
                for _ in range(len(self.bridge_groups)):
                    n = self.bridge_groups[self._bridge_position]
                    self._bridge_position = (self._bridge_position + 1) % len(self.bridge_groups)
                    if n != exclude_n and n in Ls and n in tilts:
                        return n, BRIDGE_OP, self._sample_params(BRIDGE_OP), get_regime(n, Ls[n], tilts[n])
        ep = self.state['episodes']

        while self.urgent:
            n_u, op_u = self.urgent.popleft()
            if n_u in Ls and n_u >= 105:
                reg = get_regime(n_u, Ls[n_u], tilts[n_u])
                if op_u in self.eligible_ops_for(n_u, Ls, tilts):
                    return n_u, op_u, self._sample_params(op_u), reg

        lagging = []
        frontier = []
        for n in range(105, 1001):
            L = Ls[n]
            t = tilts[n]
            g = self.gap_score(n, L)
            if g > 1e-5:
                lagging.append((n, g))
            elif n >= 450 and t >= 10 and (L % 1.0) < 0.998 and abs((L % 1.0) - 0.70710678) > 1e-4:
                frontier.append((n, 0.0))

        # v10 Balanced High-ROI allocation: 86% lagging (g > 1e-5, covering all 265 lagging groups!) vs 14% frontier
        use_lagging = bool(lagging) and (self.rng.random() < 0.86 or not frontier)
        pool = lagging if use_lagging else frontier

        scores = np.empty(len(pool), dtype=float)
        for idx, (n, g) in enumerate(pool):
            rec = self._n_rec(n)
            trials = rec['trials']
            dry = rec['dry']
            if use_lagging:
                prior = (g * 10000.0) ** 1.15 + 0.06
                if tilts[n] < 5:
                    prior *= 1.35
            else:
                prior = 1.0 + (2.5 if n >= 750 else 1.2)

            untried_boost = 3.2 if trials == 0 else (2.2 if trials <= 5 else (1.5 if trials <= 15 else 1.0))
            ema_eff = rec['dense_ema'] if rec['real_gain'] > 0 else min(rec['dense_ema'], 0.10)
            tract = 0.55 + 2.0 * ema_eff + 40000.0 * (rec['real_gain'] / max(1, trials))
            ucb = 1.0 + 1.55 * math.sqrt(math.log(ep + 10.0) / (trials + 1.0))
            # v13 ANTI-STALL + TOP-20 RECOVERY: cap zero-gain trials penalty at 60 so Top-20 laggers (24% of gap) keep ~22% compute!
            eff_dry = max(min(dry, 60), min(60, max(0, trials - 45) // 4) if rec['real_gain'] <= 0 else min(dry, 40))
            cool = 1.0 / ((1.0 + 0.16 * eff_dry) ** 1.05)
            bhpt_fresh = 1.50 if (use_lagging and 'elite_bhpt_crush' not in rec['op_dry'] and self.has_elites(n)) else 1.0
            recency = 0.05 if (n == exclude_n) else (0.10 if (ep - rec['last_ep']) < 6 else 1.0)
            scores[idx] = prior * untried_boost * tract * ucb * cool * bhpt_fresh * recency

        probs = scores / max(1e-30, float(scores.sum()))
        n = pool[int(self.rng.choice(len(pool), p=probs))][0]
        reg = get_regime(n, Ls[n], tilts[n])
        rec = self._n_rec(n)

        cand_ops = self.eligible_ops_for(n, Ls, tilts)
        roi = self.op_roi(cand_ops, reg=reg)
        # v13.3 GPU-time-share bounds: recency-aware ROI + proven-winner floors + cold-dense brick cap
        time_w = np.array([roi[op][0] for op in cand_ops], dtype=float)
        floors = np.empty(len(cand_ops), dtype=float)
        ceils = np.empty(len(cand_ops), dtype=float)
        reg_stats = self.state['op_stats'].get(reg, {})
        for i, op in enumerate(cand_ops):
            n_op_dry = min(12, rec['op_dry'].get(op, 0))
            novelty = 1.0 / (1.0 + 0.35 * n_op_dry)
            first_bhpt = 1.35 if (op == 'elite_bhpt_crush' and op not in rec['op_dry']) else 1.0
            global_gain = sum(self.state['op_stats'][r].get(op, {}).get('real_gain', 0.0) for r in REGIMES)
            global_wins = sum(self.state['op_stats'][r].get(op, {}).get('lp_wins', 0) for r in REGIMES)
            sr_op = reg_stats.get(op, {})
            bf_zero = (op == 'brick_factory_synth' and global_gain <= 0.0)
            # v17: reclaim some inactive brick share for structural trials;
            # no redistribution when no validated bridge groups are available.
            bf_cap = (0.10 if self.bridge_groups else 0.22) if bf_zero else 1.0
            time_w[i] *= novelty * first_bhpt * bf_cap
            if bf_zero:
                floors[i] = 0.0075 if self.bridge_groups else 0.015
                ceils[i] = 0.0175 if self.bridge_groups else 0.035
            elif op == 'family_brick_melt':
                low_dense = float(sr_op.get('dense_ema', 0.20)) < 0.15
                zero_reg = sr_op.get('trials', 0) >= 400 and sr_op.get('lp_wins', 0) == 0
                floors[i] = 0.045
                ceils[i] = 0.10 if zero_reg else (0.14 if low_dense else 0.22)
            else:
                floors[i] = 0.095 if global_wins >= 15 else OP_MIN_SHARE
                ceils[i] = OP_MAX_SHARE
        time_w = self._bound_probs(time_w, floors, ceils)
        ep_w = np.array([time_w[i] / roi[cand_ops[i]][1] for i in range(len(cand_ops))], dtype=float)
        ep_w = ep_w / max(1e-30, float(ep_w.sum()))
        op = cand_ops[int(self.rng.choice(len(cand_ops), p=ep_w))]
        return n, op, self._sample_params(op), reg

    def op_roi(self, ops, reg=None):
        """Regime-aware shrunk LP-certified gain per GPU-second blended with dense_ema quality factor.
        Returns (rate, avg_sec) per op."""
        gain = {op: 0.0 for op in ops}
        sec = {op: 0.0 for op in ops}
        trials = {op: 0 for op in ops}
        for reg_stats in self.state['op_stats'].values():
            for op in ops:
                st = reg_stats.get(op)
                if st:
                    gain[op] += st['real_gain']
                    sec[op] += st['gpu_sec']
                    trials[op] += st['trials']
        tot_sec = sum(sec.values())
        r0 = max((sum(gain.values()) / tot_sec) if tot_sec > 0 else 1e-9, 1e-12)

        reg_stats = self.state['op_stats'].get(reg) if reg is not None else None
        if reg_stats:
            rg_tot = sum(reg_stats.get(op, {}).get('real_gain', 0.0) for op in ops)
            rs_tot = sum(reg_stats.get(op, {}).get('gpu_sec', 0.0) for op in ops)
            r0_reg = max(0.5 * r0 + 0.5 * ((rg_tot / rs_tot) if rs_tot > 100.0 else r0), 1e-12)
        else:
            r0_reg = r0

        out = {}
        for op in ops:
            r_glob = (gain[op] + r0 * OP_PRIOR_SEC) / (sec[op] + OP_PRIOR_SEC)
            if reg_stats and op in reg_stats:
                sr = reg_stats[op]
                r_reg = (sr['real_gain'] + r0_reg * 600.0) / (sr['gpu_sec'] + 600.0)
                r_ema = float(sr.get('gain_rate_ema', 0.0))
                r_blend = 0.60 * r_reg + 0.40 * max(r_ema, 0.25 * r0_reg)
                dense_f = 0.65 + 0.90 * min(0.60, float(sr.get('dense_ema', 0.20)))
                cold_reg = 0.40 if (sr.get('trials', 0) >= 400 and sr.get('real_gain', 0.0) <= 0.0) else 1.0
                rate = (0.20 * r_glob + 0.80 * r_blend) * dense_f * cold_reg
            else:
                rate = r_glob
            avg_s = (sec[op] / trials[op]) if trials[op] >= 4 else 8.0
            out[op] = (rate, max(1.5, avg_s))
        return out

    def op_selection_weights(self, ops):
        """Per-episode pick probabilities so that each op's share of GPU *time* is proportional to its
        ROI (probability matching on gain/sec): p ~ rate / avg_sec."""
        roi = self.op_roi(ops)
        w = np.array([roi[op][0] / roi[op][1] for op in ops], dtype=float)
        return w / w.sum()

    @staticmethod
    def _bound_probs(w, floors, ceils):
        w = np.asarray(w, dtype=float)
        floors = np.asarray(floors, dtype=float)
        ceils = np.asarray(ceils, dtype=float)
        s = float(w.sum())
        w = (w / s) if s > 0 else np.full(len(w), 1.0 / len(w))
        if float(floors.sum()) >= 1.0 - 1e-9:
            return floors / floors.sum()
        if float(ceils.sum()) <= 1.0 + 1e-9:
            return ceils / ceils.sum()
        fixed = np.zeros(len(w), dtype=bool)
        for _ in range(len(w) * 2):
            low = (~fixed) & (w < floors)
            high = (~fixed) & (w > ceils)
            if not (low.any() or high.any()):
                break
            if low.any():
                fixed |= low
                w = np.where(low, floors, w)
            if high.any():
                fixed |= high
                w = np.where(high, ceils, w)
            free = ~fixed
            if not free.any():
                break
            rem = max(0.0, 1.0 - float(w[fixed].sum()))
            fs = float(w[free].sum())
            w[free] = (w[free] / fs * rem) if fs > 0 else (rem / int(free.sum()))
        return w / w.sum()

    @staticmethod
    def _floor_probs(w, floor):
        return SelfLearner._bound_probs(w, np.full(len(w), floor), np.ones(len(w)))

    def _sample_params(self, op):
        cfg = self.state['params'][op]
        out = {}
        bounds = {
            'scale': (0.4, 2.0),
            'rad': (0.45, 2.4),
            'breathe': (0.012, 0.065),
            'delta': (0.5, 2.0),
        }
        for k, d in cfg.items():
            lo, hi = bounds[k]
            v = float(self.rng.normal(d['mean'], d['std']))
            out[k] = float(np.clip(v, lo, hi))
        return out

    def record_gpu_episode(self, n, op, reg, params, best_dL, inc_inf, best_inf, best_dist, gpu_sec, passed_gate):
        self.state['episodes'] += 1
        ep = self.state['episodes']

        if best_dL > 1e-8:
            dense_r = 1.0
        elif best_inf < inc_inf - 2e-6 and best_dist > 0.025:
            dense_r = min(0.90, 0.45 + 0.45 * max(0.0, 1.0 - max(0.0, -best_dL) / 0.0004))
        elif best_dist > 0.04:
            dense_r = max(0.0, min(0.50, 0.50 * (1.0 - max(0.0, -best_dL) / 0.0012)))
        else:
            dense_r = 0.0

        rec = self._n_rec(n)
        rec['trials'] += 1
        rec['last_ep'] = ep
        rec['dense_ema'] = 0.80 * rec['dense_ema'] + 0.20 * dense_r
        # ANTI-ADDICTION FIX (R&D #4): ONLY true beat_Ln resets dry! Novelty without beating L_n still cools down!
        if best_dL > 1e-8:
            rec['dry'] = 0
            rec['op_dry'][op] = 0
        else:
            rec['dry'] = min(2000, rec['dry'] + 1)
            rec['op_dry'][op] = min(200, rec['op_dry'].get(op, 0) + 1)

        st = self.state['op_stats'][reg][op]
        st['trials'] += 1
        st['gpu_sec'] += float(gpu_sec)
        if best_dist > 0.035:
            st['novel_eps'] = st.get('novel_eps', 0) + 1
        st['dense_ema'] = 0.92 * st['dense_ema'] + 0.08 * dense_r
        if passed_gate:
            st['hits'] += 1

        if dense_r >= 0.50:
            self._update_params(op, params, lr=0.14 if dense_r < 0.9 else 0.25)
        self.save()

    def record_lp_result(self, n, op, reg, params, bucket_key, gain):
        if op in OPS and reg in self.state['op_stats']:
            st = self.state['op_stats'][reg][op]
            st['lp_sent'] += 1
            if gain > 1e-11:
                st['lp_wins'] += 1
                st['real_gain'] += float(gain)
                avg_sec = st['gpu_sec'] / max(1, st['trials'])
                st['gain_rate_ema'] = 0.85 * st['gain_rate_ema'] + 0.15 * (float(gain) / max(0.5, avg_sec))
            else:
                st['gain_rate_ema'] *= 0.985

        if bucket_key:
            b = self.state['varL_buckets'].setdefault(bucket_key, [0, 0])
            b[0] += 1
            if gain > 1e-11:
                b[1] += 1

        if gain > 1e-11:
            self.state['total_gain'] += float(gain)
            rec = self._n_rec(n)
            rec['real_gain'] += float(gain)
            rec['dry'] = 0
            if op in OPS:
                rec['op_dry'][op] = 0
                if params:
                    self._update_params(op, params, lr=0.28)
        self.save()

    def _update_params(self, op, params, lr=0.15):
        cfg = self.state['params'].get(op)
        if not cfg or not params:
            return
        for k, v in params.items():
            if k not in cfg:
                continue
            m = cfg[k]['mean']
            s = cfg[k]['std']
            new_m = (1.0 - lr) * m + lr * float(v)
            dev = abs(float(v) - m)
            new_s = (1.0 - 0.5 * lr) * s + 0.5 * lr * max(dev, 0.08 * abs(new_m) + 0.005)
            cfg[k]['mean'] = float(new_m)
            cfg[k]['std'] = float(np.clip(new_s, 0.005, 0.5))

    def should_polish_varL(self, dL_vs_Ln, inf_L, inc_inf, dist_to_inc, L_cur, reg=None, cand_tilts=None, inc_tilts=None, diff_topo=False):
        """Stage-2 Deep-varL Calibrated LP Admission Gate (R&D #22 + #28 / v9.3.1):
        - beat_Ln: ALWAYS admit!
        - beat_inc: same-topology candidates need tight dL > -0.000010 to avoid 1/698 spam.
        - diff_topo: genuinely distinct-topology candidates (R&D #28 empirically 2/13 = 15.4% win rate!)
          admitted up to dL > -0.000160 (when dL > -0.000120 or beating inc_inf by >3e-6).
        - near_dist: ONLY true pure-orth cliffs (inc_tilts < 5, e.g. 605/1000) with cand_tilts >= 20!
        """
        if dL_vs_Ln > 1e-8:
            return True, 'beat_Ln'
        # v13 fix: hard-block pure-integer orth cliffs (1000/960/959) unless genuine beat_Ln (kills 170/173 LP waste!)
        if (L_cur % 1.0) > 0.998:
            if inc_tilts is not None and inc_tilts < 5 and dL_vs_Ln > -0.000040 and dist_to_inc > 0.05 and (cand_tilts is not None and cand_tilts >= 20):
                return True, 'near_dist'
            return False, None
        if diff_topo and dL_vs_Ln > -0.000045 and (dL_vs_Ln > -0.000025 or inf_L < inc_inf - 4e-6):
            return True, 'diff_topo'
        if inf_L < inc_inf - 4e-6 and dist_to_inc > 0.030 and dL_vs_Ln > -0.000010:
            return True, 'beat_inc'
        if dL_vs_Ln > -0.000004 and inf_L < inc_inf - 1.5e-6 and dist_to_inc > 0.08:
            return True, 'beat_inc'
        if inc_tilts is not None and inc_tilts < 5 and dL_vs_Ln > -0.000060 and dist_to_inc > 0.05:
            if cand_tilts is not None and cand_tilts >= 20:
                return True, 'near_dist'
        return False, None

    # --- Persistent D4-Invariant MAP-Elites Basin Archive ---
    def _elite_file(self, n):
        return self.elite_dir / f'n_{n}.npz'

    def has_elites(self, n):
        return int(n) in self._elite_ns

    def load_elites(self, n):
        f = self._elite_file(n)
        if not f.exists():
            return []
        try:
            data = np.load(f, allow_pickle=False)
            arrs = data['arrs']
            gaps = data['gaps'] if 'gaps' in data else data['r64s']
            return [(float(gaps[i]), arrs[i].copy()) for i in range(len(gaps))]
        except Exception:
            return []

    def update_elites(self, n, candidates, max_keep=8, inc_arr=None):
        """True Topological MAP-Elites Archive (v9.3):
        - Reserves 3 tight-exploitation slots (d4 > 0.065) AND 5 protected topologically-distinct niches
          (|d_orth| >= 10 or |d_min_band| >= 10 vs incumbent, one champion per (is_dual, orth//10, min_band//10) cell)
          so rattled incumbent clones can NEVER evict dual-band / new-width stepping stones!
        - Saves interleaved [tight0, topo0, tight1, topo1, ...] so load_elites()[:2] & own_el[:4] always span both.
        """
        existing = self.load_elites(n)
        merged = existing + [(float(g), _center_pose(q)) for g, q in candidates if np.isfinite(q).all()]
        merged = [(g, q) for g, q in merged if len(q) == n]
        if not merged:
            return False
        merged.sort(key=lambda x: x[0])

        inc_sig = _topo_sig(inc_arr) if (inc_arr is not None and len(inc_arr) == n) else None
        old_best_topo = min(
            (g for g, q in existing if inc_sig is not None and len(q) == n and _is_diff_topo(_topo_sig(q), inc_sig)),
            default=1e9,
        )
        tight_kept = []
        topo_kept = []
        seen_cells = set()

        for g, q in merged:
            s_q = _topo_sig(q)
            diff_t = (inc_sig is not None) and _is_diff_topo(s_q, inc_sig)
            if diff_t and len(topo_kept) < 5 and g < 0.035:
                cell = (s_q[2] >= 12, s_q[0] // 10, s_q[2] // 10)
                if cell not in seen_cells and all(_basin_dist_d4(q, ek) > 0.065 for _, ek in topo_kept):
                    seen_cells.add(cell)
                    topo_kept.append((g, q))
                    continue
            if len(tight_kept) < 3 and g < 0.0040:
                if all(_basin_dist_d4(q, ek) > 0.065 for _, ek in tight_kept) and all(_basin_dist_d4(q, ek) > 0.065 for _, ek in topo_kept):
                    tight_kept.append((g, q))

        # Backfill if either bucket has spare capacity
        if len(tight_kept) + len(topo_kept) < max_keep:
            all_k = tight_kept + topo_kept
            for g, q in merged:
                if len(all_k) >= max_keep:
                    break
                if g < 0.0040 and all(_basin_dist_d4(q, ek) > 0.055 for _, ek in all_k):
                    tight_kept.append((g, q))
                    all_k.append((g, q))

        kept = []
        for idx in range(max(len(tight_kept), len(topo_kept))):
            if idx < len(tight_kept):
                kept.append(tight_kept[idx])
            if idx < len(topo_kept):
                kept.append(topo_kept[idx])
        kept = kept[:max_keep]

        if kept:
            tmp = self.elite_dir / f'n_{n}.tmp.npz'
            np.savez_compressed(tmp, arrs=np.stack([q for _, q in kept]), gaps=np.array([g for g, _ in kept]))
            _atomic_replace(tmp, self._elite_file(n))
            self._elite_ns.add(int(n))

        new_best_topo = min((g for g, _ in topo_kept), default=1e9)
        return (new_best_topo < old_best_topo - 1.0e-4) and (new_best_topo < 0.008)

    def clear_elites(self, n):
        f = self._elite_file(n)
        self._elite_ns.discard(int(n))
        if f.exists():
            f.unlink(missing_ok=True)

    def shift_elites_on_win(self, n, old_arr, new_arr, dL, max_keep=8):
        """Preserve distinct alternative basins & topological stepping stones across a win."""
        existing = self.load_elites(n)
        new_sig = _topo_sig(new_arr) if (new_arr is not None and len(new_arr) == n) else None
        pool = []
        for g, q in existing:
            g2 = float(g) + float(dL)
            if len(q) != n or _basin_dist_d4(q, new_arr) <= 0.055:
                continue
            diff_t = (new_sig is not None) and _is_diff_topo(_topo_sig(q), new_sig)
            if g2 < (0.035 if diff_t else 0.0040):
                pool.append((g2, q))
        if old_arr is not None and len(old_arr) == n and _basin_dist_d4(old_arr, new_arr) > 0.055:
            diff_old = (new_sig is not None) and _is_diff_topo(_topo_sig(old_arr), new_sig)
            if float(dL) < (0.030 if diff_old else 0.0040):
                pool.append((float(dL), _center_pose(old_arr)))
        if not pool:
            self.clear_elites(n)
            return
        self.clear_elites(n)
        self.update_elites(n, pool, max_keep=max_keep, inc_arr=new_arr)

    def repair_stale_elites(self, gs, Ls):
        """Re-center uncentered elites and prune stale gap=0.0 entries that lag Ls[n] (e.g. 449/582/859)."""
        from long_ipm import extent
        from merge_contact_opt import contacts
        repaired_groups = 0
        removed_entries = 0
        for n in sorted(list(self._elite_ns)):
            if n not in gs or n not in Ls:
                continue
            els = self.load_elites(n)
            if not els:
                continue
            L_n = float(Ls[n])
            inc_arr = gs[n]
            inc_sig = _topo_sig(inc_arr)
            needs_fix = False
            checked = []
            for g, eq in els:
                if len(eq) != n or not np.isfinite(eq).all():
                    needs_fix = True
                    removed_entries += 1
                    continue
                uncent = abs(eq[:, 0].mean()) > 0.25 or abs(eq[:, 1].mean()) > 0.25
                qn = _center_pose(eq) if uncent else eq
                cg = float(contacts(qn)[4].min(initial=0.0))
                real_g = float(extent(qn)) / max(0.5, 1.0 + cg) - L_n
                if uncent or g < real_g - 2e-5:
                    needs_fix = True
                diff_t = _is_diff_topo(_topo_sig(qn), inc_sig)
                lim = 0.035 if diff_t else 0.0040
                if real_g < lim:
                    checked.append((real_g, qn))
                else:
                    needs_fix = True
                    removed_entries += 1
            if needs_fix:
                repaired_groups += 1
                self.clear_elites(n)
                if checked:
                    self.update_elites(n, checked, inc_arr=inc_arr)
        return repaired_groups, removed_entries

    def write_cpu_targets(self, Ls, tilts):
        items = []
        for n in range(105, 1001):
            L = Ls[n]
            t = tilts[n]
            if t < 7 or (L % 1.0) > 0.998 or abs((L % 1.0) - 0.70710678) < 1e-5:
                continue
            g = self.gap_score(n, L)
            rec = self._n_rec(n)
            trials = rec['trials']
            dry = rec['dry']
            eff_dry = max(dry, max(0, trials - 45) if rec['real_gain'] <= 0 else dry)
            cool = 1.0 / ((1.0 + 0.16 * eff_dry) ** 1.05)
            untried = 2.0 if trials < 15 else (1.4 if trials < 45 else 1.0)
            w = ((g * 10000.0) ** 1.00 + 0.08) * (0.6 + 2.0 * min(rec['dense_ema'], 0.25) + 20000.0 * (rec['real_gain'] / max(1, trials))) * cool * untried
            if g <= 1e-6:
                w *= 0.12
            items.append([int(n), round(max(0.02, float(w)), 4)])
        out = self.data_dir / 'cpu_targets.json'
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(items), encoding='utf8')
        _atomic_replace(tmp, out)

    def telemetry_summary(self, Ls):
        ep = self.state['episodes']
        rem_gap = sum(self.gap_score(n, Ls[n]) for n in range(1, 1001))
        lag_cnt = sum(1 for n in range(1, 1001) if self.gap_score(n, Ls[n]) > 1e-6)
        tot_gpu_sec = 0.0
        tot_novel = 0
        tot_tr = 0
        agg = {}
        for op in OPS:
            tr = sum(self.state['op_stats'][r][op]['trials'] for r in REGIMES)
            hits = sum(self.state['op_stats'][r][op]['hits'] for r in REGIMES)
            wins = sum(self.state['op_stats'][r][op]['lp_wins'] for r in REGIMES)
            gn = sum(self.state['op_stats'][r][op]['real_gain'] for r in REGIMES)
            gsec = sum(self.state['op_stats'][r][op]['gpu_sec'] for r in REGIMES)
            nov = sum(self.state['op_stats'][r][op].get('novel_eps', 0) for r in REGIMES)
            tot_gpu_sec += gsec
            tot_novel += nov
            tot_tr += tr
            agg[op] = (tr, hits, wins, gn)
        parts = [f'{op[:9]}:{tr}e/{hits}h/{wins}w/{gn:.2e}' for op, (tr, hits, wins, gn) in agg.items() if tr > 0]
        vb = self.state['varL_buckets']
        dt_b = vb.get('diff_topo', [0, 0])
        b_str = f"bLn:{vb['beat_Ln'][1]}/{vb['beat_Ln'][0]} dTop:{dt_b[1]}/{dt_b[0]} bInc:{vb['beat_inc'][1]}/{vb['beat_inc'][0]}"
        new_gain = max(0.0, self.state['total_gain'] - self.state.get('legacy_gain', 0.0))
        g_per_hr = new_gain / max(1e-6, tot_gpu_sec / 3600.0) if tot_gpu_sec > 1.0 else 0.0
        nov_pct = (100.0 * tot_novel / max(1, tot_tr)) if tot_tr > 0 else 0.0
        return (
            f"[LEARNER-v17 ep={ep} lag={lag_cnt} rem_gap={rem_gap:.6f} "
            f"gain/h={g_per_hr:.5f} novel={nov_pct:.0f}% {b_str} total_gain={self.state['total_gain']:.7f}] "
            + ' | '.join(parts)
        )


def build_l_shell_lift(arr_small, L_small):
    from merge_contact_opt import geometry
    p = arr_small.copy()
    corners = p[:, None, :2] + geometry(p)[1]
    mn = corners.min((0, 1))
    p[:, :2] -= mn
    k = int(math.floor(L_small))
    shell = []
    for i in range(k + 1):
        shell.append([i + 0.5, L_small + 0.5, 0.0])
    for j in range(k):
        shell.append([L_small + 0.5, j + 0.5, 0.0])
    lifted = np.vstack([p, np.array(shell, dtype=np.float64)])
    c2 = lifted[:, None, :2] + geometry(lifted)[1]
    lifted[:, :2] -= (c2.min((0, 1)) + c2.max((0, 1))) / 2.0
    return lifted
