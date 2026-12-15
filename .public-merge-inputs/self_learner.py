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

SCHEMA_VERSION = 5

OPS = [
    'konig_crush',
    'memetic_konig_bhpt',
    'sa_epitaxial_crush',
    'fp64_bhpt_crush',
    'fp64_keystone_crush',
    'insert1_niche',
]

REGIMES = ['orth_or_45', 'n_300_500', 'n_500_750', 'n_750_1000', 'n_small']

# R&D #12 ROI op scheduler: pseudo GPU-seconds of prior at the roster mean rate, and the minimum
# per-episode pick probability every eligible op keeps (exploration, so a recovering op can show it).
OP_PRIOR_SEC = 3600.0
OP_MIN_SHARE = 0.08

DEFAULT_PARAMS = {
    'konig_crush':         {'scale': 1.0, 'rad': 1.0, 'breathe': 0.034, 'delta': 1.0},
    'memetic_konig_bhpt':  {'scale': 1.0, 'rad': 1.0, 'breathe': 0.036, 'delta': 1.0},
    'sa_epitaxial_crush':  {'scale': 1.0, 'rad': 1.0, 'breathe': 0.038, 'delta': 1.0},
    'fp64_bhpt_crush':     {'scale': 1.0, 'rad': 1.0, 'breathe': 0.036, 'delta': 1.0},
    'fp64_keystone_crush': {'scale': 1.0, 'rad': 1.0, 'breathe': 0.032, 'delta': 1.0},
    'insert1_niche':       {'scale': 1.0, 'rad': 1.0, 'breathe': 0.042, 'delta': 1.0},
}


def get_regime(n, L, tilt):
    frac = L % 1.0
    if tilt < 5 or frac > 0.998 or abs(frac - 0.70710678) < 1e-4:
        return 'orth_or_45'
    if n < 300:
        return 'n_small'
    if n < 500:
        return 'n_300_500'
    if n < 750:
        return 'n_500_750'
    return 'n_750_1000'


def _basin_dist_d4(p, q):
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
        self.leader_ref = {}
        ref_path = data_dir / 'leader_ref.json'
        if ref_path.exists():
            raw = json.loads(ref_path.read_text(encoding='utf8'))
            self.leader_ref = {int(k): float(v) for k, v in raw.items()}

        self.rng = np.random.default_rng()
        self.urgent = deque(maxlen=256)
        self.state = self._load_state()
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
        os.replace(tmp, self.state_path)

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
            ops.extend(['sa_epitaxial_crush', 'konig_crush', 'memetic_konig_bhpt'])
            return ops or ['sa_epitaxial_crush']

        # v7 ROI-pruned roster: 100% GPU focus on our 3 empirically proven win-producing engines
        # (retires 0/68 fp64_keystone_crush & 0/91 fp64_bhpt_crush dead-weight!)
        return ['konig_crush', 'memetic_konig_bhpt', 'sa_epitaxial_crush']

    def enqueue_causal(self, n, Ls, tilts, dL=1.0):
        """Deduplicated causal follow-up queue (R&D #8 + #9): routes wins straight to our 3 winning engines."""
        def push_front(item):
            if item not in self.urgent:
                self.urgent.appendleft(item)

        def push_back(item):
            if item not in self.urgent:
                self.urgent.append(item)

        push_front((n, 'sa_epitaxial_crush'))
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

    def select_episode(self, Ls, tilts, exclude_n=None):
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
            if g > 3e-5:
                lagging.append((n, g))
            elif n >= 500 and t >= 10 and (L % 1.0) < 0.998 and abs((L % 1.0) - 0.70710678) > 1e-4:
                frontier.append((n, 0.0))

        # v7 High-ROI allocation: 92% high-gap lagging (g > 3e-5) vs 8% large-n frontier (n>=500)!
        use_lagging = bool(lagging) and (self.rng.random() < 0.92 or not frontier)
        pool = lagging if use_lagging else frontier

        scores = np.empty(len(pool), dtype=float)
        for idx, (n, g) in enumerate(pool):
            rec = self._n_rec(n)
            trials = rec['trials']
            dry = rec['dry']
            if use_lagging:
                prior = (g * 10000.0) ** 1.15 + 0.25
                if tilts[n] < 5:
                    prior *= 1.35
            else:
                prior = 1.0 + (2.5 if n >= 750 else 1.2)

            # Strong coverage fairness for starved lagging groups (trials <= 8)!
            untried_boost = 3.2 if trials == 0 else (2.4 if trials <= 3 else (1.5 if trials <= 8 else 1.0))
            ema_eff = rec['dense_ema'] if rec['real_gain'] > 0 else min(rec['dense_ema'], 0.10)
            tract = 0.55 + 2.0 * ema_eff + 40000.0 * (rec['real_gain'] / max(1, trials))
            ucb = 1.0 + 1.55 * math.sqrt(math.log(ep + 10.0) / (trials + 1.0))
            cool = 1.0 / (1.0 + 0.40 * dry)
            # Untried-SA sweep bonus: prioritize the 219 lagging groups that haven't tried Warp-SA yet!
            sa_fresh = 1.65 if (use_lagging and 'sa_epitaxial_crush' not in rec['op_dry']) else 1.0
            recency = 0.05 if (n == exclude_n) else (0.10 if (ep - rec['last_ep']) < 6 else 1.0)
            noise = float(self.rng.gamma(2.5, 0.4))
            scores[idx] = prior * untried_boost * tract * ucb * cool * sa_fresh * recency * noise

        n = pool[int(np.argmax(scores))][0]
        reg = get_regime(n, Ls[n], tilts[n])
        rec = self._n_rec(n)

        cand_ops = self.eligible_ops_for(n, Ls, tilts)
        weights = self.op_selection_weights(cand_ops)
        for i, op in enumerate(cand_ops):
            n_op_dry = rec['op_dry'].get(op, 0)
            novelty = 1.0 / (1.0 + 0.90 * n_op_dry)
            # Give untried sa_epitaxial_crush a clean 1.45x first-look preference on unvisited groups
            first_sa = 1.45 if (op == 'sa_epitaxial_crush' and 'sa_epitaxial_crush' not in rec['op_dry']) else 1.0
            weights[i] *= novelty * first_sa
        weights = self._floor_probs(weights, OP_MIN_SHARE)
        op = cand_ops[int(self.rng.choice(len(cand_ops), p=weights))]
        return n, op, self._sample_params(op), reg

    def op_roi(self, ops):
        """R&D #12: real LP-certified gain per GPU-second, pooled over all regimes (wins are too rare to
        split 5 ways) and shrunk toward the roster-wide mean with OP_PRIOR_SEC of pseudo-time, so a
        lucky/unlucky handful of episodes cannot dominate. Returns (rate, avg_sec) per op."""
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
        r0 = (sum(gain.values()) / tot_sec) if tot_sec > 0 else 1e-9
        r0 = max(r0, 1e-12)
        out = {}
        for op in ops:
            rate = (gain[op] + r0 * OP_PRIOR_SEC) / (sec[op] + OP_PRIOR_SEC)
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
    def _floor_probs(w, floor):
        w = np.asarray(w, dtype=float)
        w = w / w.sum()
        k = len(w)
        if k * floor >= 1.0:
            return np.full(k, 1.0 / k)
        fixed = np.zeros(k, dtype=bool)
        for _ in range(k):
            low = (~fixed) & (w < floor)
            if not low.any():
                break
            fixed |= low
            free = ~fixed
            w = np.where(fixed, floor, w)
            w[free] = w[free] / w[free].sum() * (1.0 - floor * fixed.sum())
        return w / w.sum()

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
            rec['dry'] = min(80, rec['dry'] + 1)
            rec['op_dry'][op] = min(30, rec['op_dry'].get(op, 0) + 1)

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

        if bucket_key in self.state['varL_buckets']:
            b = self.state['varL_buckets'][bucket_key]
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

    def should_polish_varL(self, dL_vs_Ln, inf_L, inc_inf, dist_to_inc, L_cur, reg=None, cand_tilts=None, inc_tilts=None):
        """Stage-2 Deep-varL Calibrated LP Admission Gate (R&D #5 / v5.1):
        - beat_Ln: ALWAYS admit!
        - beat_inc: Stage-2 Deep varL already tightened inc_dL to ~ -0.000001..-0.000008 (5x-254x tighter!),
          so beating inc_inf by >3e-6 with dL > -0.000025 & d4 > 0.030 is high-precision & zero-spam!
        - near_dist: ONLY true pure-orth cliffs (inc_tilts < 5, e.g. 605/1000) with cand_tilts >= 20!
        """
        if dL_vs_Ln > 1e-8:
            return True, 'beat_Ln'
        if inf_L < inc_inf - 4e-6 and dist_to_inc > 0.030 and dL_vs_Ln > -0.000010:
            return True, 'beat_inc'
        if dL_vs_Ln > -0.000005 and dist_to_inc > 0.08:
            return True, 'beat_inc'
        if inc_tilts is not None and inc_tilts < 5 and dL_vs_Ln > -0.000060 and dist_to_inc > 0.05:
            if cand_tilts is not None and cand_tilts >= 20:
                return True, 'near_dist'
        return False, None

    # --- Persistent D4-Invariant MAP-Elites Basin Archive ---
    def _elite_file(self, n):
        return self.elite_dir / f'n_{n}.npz'

    def has_elites(self, n):
        return self._elite_file(n).exists()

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

    def update_elites(self, n, candidates, max_keep=6):
        existing = self.load_elites(n)
        merged = existing + [(float(g), q.astype(np.float64)) for g, q in candidates if np.isfinite(q).all()]
        merged.sort(key=lambda x: x[0])
        kept = []
        for g, q in merged:
            if len(q) != n:
                continue
            if all(_basin_dist_d4(q, ek) > 0.035 for _, ek in kept):
                kept.append((g, q))
                if len(kept) >= max_keep:
                    break
        if kept:
            tmp = self.elite_dir / f'n_{n}.tmp.npz'
            np.savez_compressed(tmp, arrs=np.stack([q for _, q in kept]), gaps=np.array([g for g, _ in kept]))
            os.replace(tmp, self._elite_file(n))

    def clear_elites(self, n):
        f = self._elite_file(n)
        if f.exists():
            f.unlink(missing_ok=True)

    def shift_elites_on_win(self, n, old_arr, new_arr, dL, max_keep=6):
        """Preserve distinct alternative basins across a win instead of wiping .elite_archive/n_{n}.npz!
        Offsets prior gaps by +dL, drops entries too close to new_arr or > 0.004 behind, and archives old_arr.
        """
        existing = self.load_elites(n)
        pool = []
        for g, q in existing:
            g2 = float(g) + float(dL)
            if len(q) == n and g2 < 0.0040 and _basin_dist_d4(q, new_arr) > 0.035:
                pool.append((g2, q))
        if old_arr is not None and len(old_arr) == n and float(dL) < 0.0035 and _basin_dist_d4(old_arr, new_arr) > 0.035:
            pool.append((float(dL), old_arr.astype(np.float64)))
        pool.sort(key=lambda x: x[0])
        kept = []
        for g, q in pool:
            if all(_basin_dist_d4(q, ek) > 0.035 for _, ek in kept):
                kept.append((g, q))
                if len(kept) >= max_keep:
                    break
        if kept:
            tmp = self.elite_dir / f'n_{n}.tmp.npz'
            np.savez_compressed(tmp, arrs=np.stack([q for _, q in kept]), gaps=np.array([g for g, _ in kept]))
            os.replace(tmp, self._elite_file(n))
        else:
            self.clear_elites(n)

    def write_cpu_targets(self, Ls, tilts):
        items = []
        for n in range(105, 1001):
            L = Ls[n]
            t = tilts[n]
            if t < 7 or (L % 1.0) > 0.998 or abs((L % 1.0) - 0.70710678) < 1e-5:
                continue
            g = self.gap_score(n, L)
            rec = self._n_rec(n)
            w = ((g * 10000.0) ** 0.85 + 0.15) * (0.6 + 2.0 * min(rec['dense_ema'], 0.25) + 20000.0 * (rec['real_gain'] / max(1, rec['trials'])))
            if g <= 1e-6:
                w *= 0.15
            items.append([int(n), round(max(0.05, float(w)), 4)])
        out = self.data_dir / 'cpu_targets.json'
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(items), encoding='utf8')
        os.replace(tmp, out)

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
        b_str = f"bLn:{vb['beat_Ln'][1]}/{vb['beat_Ln'][0]} bInc:{vb['beat_inc'][1]}/{vb['beat_inc'][0]}"
        new_gain = max(0.0, self.state['total_gain'] - self.state.get('legacy_gain', 0.0))
        g_per_hr = new_gain / max(1e-6, tot_gpu_sec / 3600.0) if tot_gpu_sec > 1.0 else 0.0
        nov_pct = (100.0 * tot_novel / max(1, tot_tr)) if tot_tr > 0 else 0.0
        return (
            f"[LEARNER-v9.2 ep={ep} lag={lag_cnt} rem_gap={rem_gap:.6f} "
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
