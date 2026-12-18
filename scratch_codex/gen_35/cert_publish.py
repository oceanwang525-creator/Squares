"""Strict official dual-certification publisher + recursive L-shell cascade for Gen 35+.

NEVER claims a win without passing BOTH official raw CSV AND full 500,500-row pandas
round-trip `evaluate` checks (valid == [1000, 1000], strict worse-mode decrease, exact SHA256).
"""
from __future__ import annotations
import csv, hashlib, io, json, math, os, sys, time, uuid
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from decimal import Decimal as D
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
sys.path[:0] = [str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
import pandas as pd
from score_union import header, split, transport, judge, key, mp
from corner_soc import _serialize, _box
from corner_soc_sparse import _precision_clearance, run_sparse_soc
from family_bricks import sat_max_overlap, rect_bbox
from self_learner import build_l_shell_lift

METRIC_FILE = ROOT / 'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py'
METRIC_TAG = hashlib.sha256(METRIC_FILE.read_bytes()).hexdigest()[:12] + '-' + mp.__version__
CACHE_PATHS = (ROOT / f'merge-metric-{METRIC_TAG}.jsonl', DATA / f'checked-{METRIC_TAG}.jsonl')


def atomic_write(path: Path, data: bytes):
    tmp = path.parent / f'.gen35-{uuid.uuid4().hex}.tmp'
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _parse_block(block: str) -> np.ndarray:
    """(x, y, angle) rows of one serialized group block (header line skipped)."""
    lines = block.splitlines()[1:]
    return np.array([row.split(',')[3:] for row in lines], dtype=np.float64)


def find_best_book() -> Tuple[Path, dict, D]:
    best = None
    for jf in ROOT.glob('optimized-*.json'):
        p = jf.with_suffix('.csv')
        if not p.is_file():
            continue
        try:
            m = json.loads(jf.read_bytes())
            ss = tuple(D(v) for v in m['scores'])
            if len(ss) == 2 and all(x.is_finite() for x in ss) and m.get('valid') == [1000, 1000]:
                sc = max(ss)
                if best is None or sc < best[2]:
                    best = (p, m, sc)
        except Exception:
            continue
    if best is None:
        raise RuntimeError('No valid optimized-*.csv/.json book found')
    return best


class CertifiedBookManager:
    """Loads current official book, certifies single/batch candidates with L-shell cascade, publishes atomically."""

    def __init__(self):
        self.cache: Dict[str, Optional[str]] = {}
        for f in CACHE_PATHS:
            if f.exists():
                for ln in f.read_text(encoding='utf8').splitlines():
                    if ln.strip():
                        k, v = json.loads(ln)
                        self.cache[k] = v
        self.reload()

    def reload(self):
        # Build everything in locals and publish the new state at the end, so a reader never sees a
        # half-filled gs/Ls dict (v21.2).
        p, m, sc = find_best_book()
        raw_bytes = p.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == m['sha256'], f'SHA mismatch on {p.name}'
        raw_txt = raw_bytes.decode('utf8')
        raw_blocks = split(raw_txt)
        tr_blocks = split(transport(raw_txt))
        L_raw: List[D] = []
        L_tr: List[D] = []
        new_cache = {}
        for i in range(1, 1001):
            for blocks, out_list in ((raw_blocks, L_raw), (tr_blocks, L_tr)):
                b = blocks[i - 1]
                k = key(b)
                if k not in self.cache:
                    self.cache[k] = new_cache[k] = judge((i, b))[1]
                v = self.cache[k]
                if v is None:
                    raise RuntimeError(f'Baseline invalid on n={i}')
                out_list.append(D(v))
        if new_cache:
            self._append_cache(new_cache)
        gs: Dict[int, np.ndarray] = {}
        Ls: Dict[int, float] = {}
        for n in range(1, 1001):
            gs[n] = _parse_block(raw_blocks[n - 1])
            Ls[n] = float(max(L_raw[n - 1], L_tr[n - 1]))
        ref: Dict[int, float] = {
            int(k): float(v) for k, v in json.loads((DATA / 'leader_ref.json').read_text(encoding='utf8')).items()
        }
        self.raw_blocks, self.tr_blocks, self.L_raw, self.L_tr = raw_blocks, tr_blocks, L_raw, L_tr
        self.gs, self.Ls, self.ref = gs, Ls, ref
        self.path, self.meta, self.worse_score = p, m, sc

    def _refresh_after_publish(self, dest: Path, sha: str, joined: str, full_tr: List[str],
                               wins: List[int], new_L_raw: List[D], new_L_tr: List[D]) -> bool:
        """Adopt the book this manager just certified and wrote, without re-reading and re-transporting
        28 MB (~1.3s saved per publish). Produces exactly the state reload() would: it only proceeds if
        `dest` is now the best book on disk, its bytes hash to `sha`, and every changed block's cached
        official value equals the certified one; anything else falls back to a full reload().
        """
        try:
            cur_p, cur_m, cur_sc = find_best_book()
            if cur_p != dest or cur_m.get('sha256') != sha:
                self.reload()
                return False
            if hashlib.sha256(dest.read_bytes()).hexdigest() != sha or len(full_tr) != 1000:
                self.reload()
                return False
            raw_blocks = split(joined)
            gs = dict(self.gs)
            Ls = dict(self.Ls)
            for n in wins:
                vr = self.cache.get(key(raw_blocks[n - 1]))
                vt = self.cache.get(key(full_tr[n - 1]))
                if vr is None or vt is None or D(vr) != new_L_raw[n - 1] or D(vt) != new_L_tr[n - 1]:
                    self.reload()
                    return False
                gs[n] = _parse_block(raw_blocks[n - 1])
                Ls[n] = float(max(new_L_raw[n - 1], new_L_tr[n - 1]))
            self.raw_blocks, self.tr_blocks = raw_blocks, list(full_tr)
            self.L_raw, self.L_tr = list(new_L_raw), list(new_L_tr)
            self.gs, self.Ls = gs, Ls
            self.path, self.meta, self.worse_score = cur_p, cur_m, cur_sc
            return True
        except Exception:
            self.reload()
            return False

    def _append_cache(self, entries: Dict[str, Optional[str]]):
        with CACHE_PATHS[1].open('a', encoding='utf8') as f:
            for k, v in entries.items():
                f.write(json.dumps([k, v]) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def _eval_block(self, n: int, blk: str, extra_cache: dict) -> Optional[D]:
        k = key(blk)
        if k not in self.cache:
            self.cache[k] = extra_cache[k] = judge((n, blk))[1]
        v = self.cache[k]
        return D(v) if v is not None else None

    def try_certify_and_publish(
        self,
        candidates: List[Tuple[int, np.ndarray, str]],
        gen_tag: str = 'gen35',
        cascade_lshell: bool = True,
        polish_cascade: bool = True,
    ) -> Optional[dict]:
        """Try certifying & publishing a list of (n, arr, algo_tag) candidates.
        Automatically attempts recursive L-shell lifts (n -> n + 2*m + 1) on every certified win!
        Returns publish report dict if any strict dual win was published, else None.
        """
        if (ROOT / 'STOP_CODEX.txt').exists() or (ROOT / 'STOP.txt').exists():
            return None
        # Ensure we're synced with latest book on disk
        cur_p, _, _ = find_best_book()
        if cur_p != self.path:
            self.reload()

        extra_cache: Dict[str, Optional[str]] = {}
        winners: Dict[int, Tuple[D, D, D, str, np.ndarray, str]] = {}  # n -> (maxL, Lr, Lt, raw_blk, arr, algo)

        queue = list(candidates)
        processed = 0
        while queue:
            n, arr, algo = queue.pop(0)
            processed += 1
            if not (1 <= n <= 1000) or arr is None or arr.shape != (n, 3) or not np.isfinite(arr).all():
                continue
            q, side = _precision_clearance(arr)
            if sat_max_overlap(q) > 0.0:
                continue
            cur_Lr = winners[n][1] if n in winners else self.L_raw[n - 1]
            cur_Lt = winners[n][2] if n in winners else self.L_tr[n - 1]
            if side >= float(min(cur_Lr, cur_Lt)) + 1e-9:
                continue
            # Micro-inflation backoff so 1e-15 mpmath/pandas round-trip overlaps NEVER drop a valid millimeter win!
            raw_blk = tr_blk = None
            Lr = Lt = None
            q_ok = None
            for eps_inf in (0.0, 2e-12, 1e-11, 5e-11, 2e-10, 1e-9, 1e-8):
                q_try = q if eps_inf == 0.0 else np.column_stack([q[:, :2] * (1.0 + eps_inf), q[:, 2]])
                rb = _serialize(q_try)
                tb = transport(rb)
                lr_v = self._eval_block(n, rb, extra_cache)
                if lr_v is None:
                    continue
                lt_v = self._eval_block(n, tb, extra_cache)
                if lt_v is None:
                    continue
                raw_blk, tr_blk, Lr, Lt, q_ok = rb, tb, lr_v, lt_v, q_try
                break
            if Lr is None or Lt is None or Lr >= cur_Lr or Lt >= cur_Lt:
                continue
            q = q_ok
            winners[n] = (max(Lr, Lt), Lr, Lt, raw_blk, q, algo)
            dL_win = float(cur_Lt - Lt)
            print(f'  [CERT-WIN] n={n:4d} ({algo}) L: {float(cur_Lt):.9f} -> {float(Lt):.9f} '
                  f'(dL={dL_win:+.9f}, score_gain={dL_win/math.sqrt(n):+.9f})', flush=True)

            # Recursive L-shell cascade: n -> n + 2*m + 1 (if L_new + 1.0 < L_{n_next})!
            if cascade_lshell and dL_win > 1e-8:
                m_box = int(math.floor(float(Lt)))
                n_next = n + 2 * m_box + 1
                if n_next <= 1000:
                    cur_next_L = float(winners[n_next][2] if n_next in winners else self.L_tr[n_next - 1])
                    if float(Lt) + 1.0 < cur_next_L - 1e-7:
                        lifted = build_l_shell_lift(q, float(Lt))
                        if lifted is not None and len(lifted) == n_next:
                            if polish_cascade:
                                try:
                                    pol = run_sparse_soc(lifted, steps=16, budget=8.0,
                                                         initial_radius=0.00035, max_rad=0.0012, finish=True)
                                    if pol is not None:
                                        lifted = pol
                                except Exception:
                                    pass
                            queue.append((n_next, lifted, f'{algo}+lift{n}'))

        if not winners:
            if extra_cache:
                self._append_cache(extra_cache)
            return None

        # Full 500,500-row pandas transport verification!
        selected = self.raw_blocks.copy()
        for n, (_, _, _, raw_blk, _, _) in winners.items():
            selected[n - 1] = raw_blk
        joined = header + ''.join(b[len(header):] for b in selected)
        full_tr = split(transport(joined))
        assert len(full_tr) == 1000
        # Verify untouched 999+ groups are byte-identical in full transport
        for n in range(1, 1001):
            if n not in winners:
                assert full_tr[n - 1] == self.tr_blocks[n - 1], f'Full transport mutated untouched n={n}'

        # Re-judge every changed group inside the full-file transport
        new_L_raw = list(self.L_raw)
        new_L_tr = list(self.L_tr)
        verified_wins = []
        for n in sorted(winners):
            _, Lr, _, raw_blk, q_win, algo = winners[n]
            Lt_full = self._eval_block(n, full_tr[n - 1], extra_cache)
            if Lt_full is None or Lt_full >= self.L_tr[n - 1] or Lr >= self.L_raw[n - 1]:
                # Drop any group failing full-file transport
                selected[n - 1] = self.raw_blocks[n - 1]
                continue
            new_L_raw[n - 1] = Lr
            new_L_tr[n - 1] = Lt_full
            verified_wins.append(n)

        if not verified_wins:
            if extra_cache:
                self._append_cache(extra_cache)
            return None

        # Rebuild if any group was dropped
        if len(verified_wins) != len(winners):
            joined = header + ''.join(b[len(header):] for b in selected)
            full_tr = split(transport(joined))
            for n in range(1, 1001):
                if n not in verified_wins:
                    assert full_tr[n - 1] == self.tr_blocks[n - 1]

        s_raw = sum(new_L_raw[i] / D(i + 1).sqrt() - 1 for i in range(1000))
        s_tr = sum(new_L_tr[i] / D(i + 1).sqrt() - 1 for i in range(1000))
        assert max(s_raw, s_tr) < self.worse_score, 'Combined worse score did not strictly decrease'

        payload = joined.encode('utf8')
        sha = hashlib.sha256(payload).hexdigest()
        # Use 15-decimal filename if unique, else 26-decimal (matching existing convention)
        name15 = f'optimized-{s_raw.quantize(D("0.000000000000001"))}.csv'
        dest = ROOT / name15
        if dest.exists() or dest.with_suffix('.json').exists():
            name26 = f'optimized-{s_raw.quantize(D("0.00000000000000000000000001"))}.csv'
            dest = ROOT / name26
        assert not dest.exists() and not dest.with_suffix('.json').exists(), f'Destination collision: {dest}'

        # Emit per-group eligible CSVs into .public-merge-inputs/
        emitted = []
        for n in verified_wins:
            blk_bytes = selected[n - 1].encode('utf8')
            d20 = hashlib.sha256(blk_bytes).hexdigest()[:20]
            out_e = DATA / f'eligible-cycle-codex-{d20}-{n}.csv'
            if not out_e.exists():
                atomic_write(out_e, blk_bytes)
            emitted.append(out_e.name)

        if extra_cache:
            self._append_cache(extra_cache)

        meta_out = dict(
            scores=[str(s_raw), str(s_tr)],
            valid=[1000, 1000],
            source=self.path.name,
            sha256=sha,
            improvements={str(n): f'{gen_tag}:{winners[n][5]}' for n in verified_wins},
            gains={
                str(n): [
                    str((self.L_raw[n - 1] - new_L_raw[n - 1]) / D(n).sqrt()),
                    str((self.L_tr[n - 1] - new_L_tr[n - 1]) / D(n).sqrt()),
                ]
                for n in verified_wins
            },
        )
        atomic_write(dest, payload)
        atomic_write(dest.with_suffix('.json'), (json.dumps(meta_out, indent=2) + '\n').encode('utf8'))

        old_worse = self.worse_score
        self._refresh_after_publish(dest, sha, joined, full_tr, verified_wins, new_L_raw, new_L_tr)
        report = dict(
            book=dest.name,
            sha256=sha,
            wins=verified_wins,
            old_worse=str(old_worse),
            new_raw=str(s_raw),
            new_tr=str(s_tr),
            total_gain=str(old_worse - max(s_raw, s_tr)),
            eligible=emitted,
        )
        print(f'=== PUBLISHED {dest.name} | wins={verified_wins} | gain={float(old_worse - max(s_raw, s_tr)):+.9f} '
              f'| worse={s_tr} ===', flush=True)
        return report


if __name__ == '__main__':
    mgr = CertifiedBookManager()
    print(f'CertifiedBookManager OK: {mgr.path.name} worse={mgr.worse_score}')
