"""Unified Pareto Brick Catalog, Harvester, and Downstream Impact Hole-Finder.

Harvests exact zero-overlap rectangular surplus bricks B = (w, h, g, fx, fy)
containing w*h + g unit squares in [0, w+fx] x [0, h+fy] from:
  1. Current best certified optimized-*.csv (all 1,000 packings + corner sub-windows)
  2. Topological MAP-Elites archive (.elite_archive/n_*.npz)
  3. Historical pre-synthesized brick JSONs in archive/algorithms.zip
  4. Newly GPU-synthesized bricks stored in .brick_catalog/

Provides:
  - Exact SAT pairwise overlap check (vectorized cKDTree)
  - D4 brick transformations (id, rot90, rot180, rot270, flipx, flipy, T, T_rot180)
  - True 3D-Pareto pruning per g (w, h, f = max(fx, fy))
  - Downstream multi-brick impact scoring to identify the highest-leverage
    Pareto brick holes (w, h, g) for GPU Brick Factory synthesis!
"""
from __future__ import annotations

import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent
for _p in (DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

CATALOG_DIR = ROOT / '.brick_catalog'


def half_extent(th: np.ndarray) -> np.ndarray:
    return 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))


def rect_bbox(arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Shift arr (N, 3) so min corner is (0, 0), return (shifted, W, H)."""
    q = np.asarray(arr, dtype=np.float64).copy()
    h = half_extent(q[:, 2])
    xmin = float((q[:, 0] - h).min())
    ymin = float((q[:, 1] - h).min())
    q[:, 0] -= xmin
    q[:, 1] -= ymin
    W = float((q[:, 0] + h).max())
    H = float((q[:, 1] + h).max())
    return q, W, H


def sat_max_overlap(arr: np.ndarray) -> float:
    """Exact max pairwise SAT overlap (<= 0 means strictly non-overlapping)."""
    if len(arr) <= 1:
        return -1.0
    pairs = cKDTree(arr[:, :2]).query_pairs(1.415, output_type='ndarray')
    if len(pairs) == 0:
        return -1.0
    i, j = pairs[:, 0], pairs[:, 1]
    dx = arr[i, 0] - arr[j, 0]
    dy = arr[i, 1] - arr[j, 1]
    ci, si = np.cos(arr[i, 2]), np.sin(arr[i, 2])
    cj, sj = np.cos(arr[j, 2]), np.sin(arr[j, 2])
    co = ci * cj + si * sj
    so = si * cj - ci * sj
    rad = 0.5 * (1.0 + np.abs(co) + np.abs(so))
    sep = np.maximum(
        np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
        np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
    )
    return float((rad - sep).max())


def sat_total_penalty(arr: np.ndarray) -> float:
    """Exact sum of squared SAT overlaps across all pairs."""
    if len(arr) <= 1:
        return 0.0
    pairs = cKDTree(arr[:, :2]).query_pairs(1.415, output_type='ndarray')
    if len(pairs) == 0:
        return 0.0
    i, j = pairs[:, 0], pairs[:, 1]
    dx = arr[i, 0] - arr[j, 0]
    dy = arr[i, 1] - arr[j, 1]
    ci, si = np.cos(arr[i, 2]), np.sin(arr[i, 2])
    cj, sj = np.cos(arr[j, 2]), np.sin(arr[j, 2])
    co = ci * cj + si * sj
    so = si * cj - ci * sj
    rad = 0.5 * (1.0 + np.abs(co) + np.abs(so))
    sep = np.maximum(
        np.maximum(np.abs(dx * ci + dy * si), np.abs(dy * ci - dx * si)),
        np.maximum(np.abs(dx * cj + dy * sj), np.abs(dy * cj - dx * sj)),
    )
    ov = np.maximum(0.0, rad - sep)
    return float(np.sum(ov * ov))


def d4_brick(brick: dict, op: str) -> dict:
    """Apply D4 symmetry to a brick dict, preserving exact bbox origin (0, 0)."""
    q = brick['arr'].copy()
    w, h = int(brick['w']), int(brick['h'])
    W, H = float(brick['W']), float(brick['H'])
    if op == 'id':
        nw, nh = w, h
    elif op == 'flipx':
        q[:, 0] = W - q[:, 0]; q[:, 2] = -q[:, 2]; nw, nh = w, h
    elif op == 'flipy':
        q[:, 1] = H - q[:, 1]; q[:, 2] = -q[:, 2]; nw, nh = w, h
    elif op == 'rot180':
        q[:, 0] = W - q[:, 0]; q[:, 1] = H - q[:, 1]; nw, nh = w, h
    elif op == 'T':
        q[:, 0], q[:, 1] = q[:, 1].copy(), q[:, 0].copy(); q[:, 2] = -q[:, 2]; nw, nh = h, w
    elif op == 'rot90':
        x0, y0 = q[:, 0].copy(), q[:, 1].copy()
        q[:, 0] = H - y0; q[:, 1] = x0; q[:, 2] = q[:, 2] + 0.5 * math.pi; nw, nh = h, w
    elif op == 'rot270':
        x0, y0 = q[:, 0].copy(), q[:, 1].copy()
        q[:, 0] = y0; q[:, 1] = W - x0; q[:, 2] = q[:, 2] - 0.5 * math.pi; nw, nh = h, w
    elif op == 'T180':
        x0, y0 = q[:, 0].copy(), q[:, 1].copy()
        q[:, 0] = H - y0; q[:, 1] = W - x0; q[:, 2] = -q[:, 2]; nw, nh = h, w
    else:
        raise ValueError(f'unknown D4 op {op}')
    q[:, 2] = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    q, nW, nH = rect_bbox(q)
    return {
        'w': nw, 'h': nh, 'g': int(brick['g']),
        'W': nW, 'H': nH, 'fx': nW - nw, 'fy': nH - nh, 'f': max(nW - nw, nH - nh),
        'arr': q, 'tag': f"{brick['tag']}_{op}",
    }


def make_brick(w: int, h: int, g: int, arr: np.ndarray, tag: str = '', check_ov: bool = True) -> Optional[dict]:
    q = np.asarray(arr, dtype=np.float64).copy()
    if q.ndim != 2 or q.shape[1] != 3 or len(q) != w * h + g:
        return None
    if w < 2 or h < 2 or g < 1:
        return None
    q[:, 2] = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    q, W, H = rect_bbox(q)
    fx, fy = W - w, H - h
    f = max(fx, fy)
    if f >= 0.992 or fx < -0.25 or fy < -0.25:
        return None
    if check_ov:
        ov = sat_max_overlap(q)
        if ov > 2e-5:
            return None
        if ov > 0.0:
            # Tiny inflation to guarantee exact feasibility
            scale = (1.0 + 1e-10) / (1.0 - ov)
            q[:, :2] *= scale
            q, W, H = rect_bbox(q)
            fx, fy = W - w, H - h
            f = max(fx, fy)
            if f >= 0.992:
                return None
    return {
        'w': int(w), 'h': int(h), 'g': int(g),
        'W': float(W), 'H': float(H), 'fx': float(fx), 'fy': float(fy), 'f': float(f),
        'arr': q, 'tag': str(tag),
    }


def extract_subbricks_from_packing(arr: np.ndarray, tag_prefix: str, min_tilt: int = 4) -> List[dict]:
    """Carve clean corner & interior tilted rectangular sub-bricks from a packing."""
    q, W0, H0 = rect_bbox(arr)
    L = max(W0, H0)
    m = int(math.floor(L))
    f = L - m
    if f > 0.985 or m < 5:
        return []
    ang = ((q[:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    tilt = np.abs(ang) > 0.02
    if int(tilt.sum()) < min_tilt:
        return []
    h = half_extent(q[:, 2])
    x_lo, x_hi = q[:, 0] - h, q[:, 0] + h
    y_lo, y_hi = q[:, 1] - h, q[:, 1] + h

    best: Dict[Tuple[int, int, int], Tuple[float, np.ndarray, str]] = {}
    for corner in ('TL', 'BR', 'BL', 'TR'):
        for w in range(3, m - 1):
            mx = (x_hi <= w + f + 0.032) if corner in ('TL', 'BL') else (x_lo >= m - w - 0.032)
            if int((mx & tilt).sum()) < min_tilt:
                continue
            for h_i in range(3, m - 1):
                my = (y_lo >= m - h_i - 0.032) if corner in ('TL', 'TR') else (y_hi <= h_i + f + 0.032)
                mask = mx & my
                cnt = int(mask.sum())
                g = cnt - w * h_i
                if g < 1 or int((mask & tilt).sum()) < min_tilt:
                    continue
                W = float(x_hi[mask].max() - x_lo[mask].min())
                H = float(y_hi[mask].max() - y_lo[mask].min())
                fc = max(W - w, H - h_i)
                if fc <= f + 0.010 and fc < 0.985:
                    key = (w, h_i, g)
                    if key not in best or fc < best[key][0]:
                        best[key] = (fc, q[mask], f'{tag_prefix}_{corner}')

    out = []
    for (w, h_i, g), (_, sub, tag) in best.items():
        b = make_brick(w, h_i, g, sub, tag=tag, check_ov=False)
        if b is not None:
            out.append(b)
    return out


class BrickCatalog:
    """Manages the persistent Pareto catalog of rectangular surplus bricks."""

    def __init__(self, catalog_dir: Path = CATALOG_DIR):
        self.dir = Path(catalog_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        # Canonical key: (w, h, g) with w <= h -> list of up to max_per_shape distinct bricks sorted by f
        self.by_shape: Dict[Tuple[int, int, int], List[dict]] = {}
        self.max_per_shape = 3

    def add(self, brick: Optional[dict], check_ov: bool = False) -> bool:
        if brick is None:
            return False
        if brick['w'] > brick['h']:
            brick = d4_brick(brick, 'T')
        key = (brick['w'], brick['h'], brick['g'])
        cur = self.by_shape.get(key, [])
        is_1d = (brick['fx'] <= 0.010) or (brick['fy'] <= 0.010)
        # Quick prune if worse than worst stored and full (never quick-prune protected 1D-tight bricks!)
        if not is_1d and len(cur) >= self.max_per_shape and brick['f'] >= cur[-1]['f'] - 1e-6:
            return False
        if check_ov and sat_max_overlap(brick['arr']) > 2e-5:
            return False
        # Deduplicate near-identical f, 1D-tight class, & tilt counts
        ang = ((brick['arr'][:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        nt = int(np.sum(np.abs(ang) > 0.02))
        b_mode = (brick['fx'] <= 0.010, brick['fy'] <= 0.010)
        for i, old in enumerate(cur):
            old_mode = (old['fx'] <= 0.010, old['fy'] <= 0.010)
            if old_mode != b_mode:
                continue
            old_ang = ((old['arr'][:, 2] + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
            old_nt = int(np.sum(np.abs(old_ang) > 0.02))
            if abs(old['f'] - brick['f']) < 1e-4 and abs(old_nt - nt) <= 2:
                if brick['f'] < old['f'] - 1e-7:
                    cur[i] = brick
                    cur.sort(key=lambda b: b['f'])
                    self.by_shape[key] = cur
                    return True
                return False
        cur.append(brick)
        # Keep best 2 symmetric + best 1D-tight slot (total <= max_per_shape=3)
        sym = sorted([b for b in cur if b['fx'] > 0.010 and b['fy'] > 0.010], key=lambda b: b['f'])[:2]
        t1d = sorted([b for b in cur if b['fx'] <= 0.010 or b['fy'] <= 0.010], key=lambda b: b['f'])[:2]
        merged = sorted(sym + t1d, key=lambda b: b['f'])
        self.by_shape[key] = merged[:max(self.max_per_shape, len(t1d) + 2)]
        return True

    def harvest_all(self, csv_path: Path, include_zip: bool = True, include_elites: bool = True) -> dict:
        t0 = time.monotonic()
        stats = {'whole': 0, 'carved': 0, 'zip': 0, 'elites': 0}
        df = pd.read_csv(csv_path)
        gs = {int(n): g[['x', 'y', 'angle']].to_numpy().copy() for n, g in df.groupby('n')}
        for n, arr in gs.items():
            k = int(math.isqrt(n))
            S = n - k * k
            if S >= 1:
                b = make_brick(k, k, S, arr, tag=f'whole_n{n}', check_ov=False)
                if self.add(b):
                    stats['whole'] += 1
            if n >= 15:
                for b in extract_subbricks_from_packing(arr, f'n{n}'):
                    if self.add(b):
                        stats['carved'] += 1

        if include_elites:
            el_dir = ROOT / '.elite_archive'
            if el_dir.exists():
                for npz in sorted(el_dir.glob('n_*.npz')):
                    try:
                        n_val = int(npz.stem.split('_')[1])
                        if n_val < 50:
                            continue
                        d = np.load(npz)
                        arrs = d['arrs'] if 'arrs' in d.files else [d[k] for k in sorted(d.files) if k.startswith('arr_')]
                        for idx_e in range(min(4, len(arrs))):
                            arr = arrs[idx_e].astype(np.float64)
                            for b in extract_subbricks_from_packing(arr, f'el{n_val}_{idx_e}'):
                                if self.add(b, check_ov=True):
                                    stats['elites'] += 1
                    except Exception:
                        pass

        if include_zip:
            zpath = ROOT / 'archive' / 'algorithms.zip'
            if zpath.exists():
                with zipfile.ZipFile(zpath) as z:
                    for name in z.namelist():
                        if ('/bricks/' in name or 'brick_' in name) and name.endswith('.json'):
                            try:
                                raw = json.loads(z.read(name))
                                items = raw if isinstance(raw, list) else [raw]
                                for item in items:
                                    if isinstance(item, dict) and all(k in item for k in ('w', 'h', 'g', 'x', 'y', 'th')):
                                        w, h, g = int(item['w']), int(item['h']), int(item['g'])
                                        arr = np.column_stack([
                                            np.asarray(item['x'], float),
                                            np.asarray(item['y'], float),
                                            np.asarray(item['th'], float),
                                        ])
                                        b = make_brick(w, h, g, arr, tag='zip_' + name.split('/')[-1].replace('.json', ''), check_ov=True)
                                        if self.add(b):
                                            stats['zip'] += 1
                            except Exception:
                                pass

        stats['elapsed'] = round(time.monotonic() - t0, 2)
        stats['total_shapes'] = len(self.by_shape)
        stats['total_bricks'] = sum(len(v) for v in self.by_shape.values())
        return stats

    def save(self) -> None:
        index = []
        arrays = {}
        idx = 0
        for key in sorted(self.by_shape):
            for b in self.by_shape[key]:
                kname = f'b_{idx}'
                arrays[kname] = b['arr'].astype(np.float64)
                index.append({
                    'k': kname, 'w': b['w'], 'h': b['h'], 'g': b['g'],
                    'W': b['W'], 'H': b['H'], 'fx': b['fx'], 'fy': b['fy'], 'f': b['f'],
                    'tag': b['tag'],
                })
                idx += 1
        np.savez_compressed(self.dir / 'bricks_arr.npz', **arrays)
        tmp = self.dir / 'bricks_index.tmp'
        tmp.write_text(json.dumps(index), encoding='utf-8')
        tmp.replace(self.dir / 'bricks_index.json')

    def load(self) -> bool:
        idx_p = self.dir / 'bricks_index.json'
        arr_p = self.dir / 'bricks_arr.npz'
        if not idx_p.exists() or not arr_p.exists():
            return False
        index = json.loads(idx_p.read_text(encoding='utf-8'))
        data = np.load(arr_p)
        self.by_shape.clear()
        for meta in index:
            b = {
                'w': int(meta['w']), 'h': int(meta['h']), 'g': int(meta['g']),
                'W': float(meta['W']), 'H': float(meta['H']),
                'fx': float(meta['fx']), 'fy': float(meta['fy']), 'f': float(meta['f']),
                'tag': meta['tag'], 'arr': data[meta['k']].copy(),
            }
            self.by_shape.setdefault((b['w'], b['h'], b['g']), []).append(b)
        return True

    def oriented_pareto_by_g(self, include_secondary: bool = False) -> Dict[int, List[dict]]:
        """Return oriented (both wxh and hxw) 3D-Pareto bricks per g, sorted by f ascending.
        v13 fix: applies true 3D-Pareto pruning even when include_secondary=True (keeping up to 2
        bricks per undominated (w,h) cell + always preserving 1D-tight strips) -> 6x faster!"""
        raw: Dict[int, List[dict]] = {}
        for (w, h, g), lst in self.by_shape.items():
            pick = lst[:2] if include_secondary else lst[:1]
            for b in pick:
                raw.setdefault(g, []).append(b)
                if w != h:
                    raw[g].append(d4_brick(b, 'T'))
        out: Dict[int, List[dict]] = {}
        for g, lst in raw.items():
            lst.sort(key=lambda b: (b['w'], b['h'], b['f']))
            kept = []
            cell_cnt: Dict[Tuple[int, int], int] = {}
            for b in lst:
                is_1d = (b['fx'] <= 0.010) or (b['fy'] <= 0.010)
                cell = (b['w'], b['h'])
                if not is_1d:
                    # Strictly dominated by a smaller/equal box with strictly better f?
                    if any(k['w'] <= b['w'] and k['h'] <= b['h'] and (k['w'] < b['w'] or k['h'] < b['h']) and k['f'] <= b['f'] + 1e-7 for k in kept):
                        continue
                    lim = 2 if include_secondary else 1
                    if cell_cnt.get(cell, 0) >= lim:
                        continue
                    cell_cnt[cell] = cell_cnt.get(cell, 0) + 1
                kept.append(b)
            kept.sort(key=lambda b: b['f'])
            out[g] = kept
        return out

    def find_pareto_holes(self, Ls: Dict[int, float], leader_ref: Dict[int, float],
                          g_range=range(2, 16), w_range=range(5, 16), h_range=range(8, 24)) -> List[dict]:
        """Rank candidate brick shapes (w, h, g) by how many downstream n values & total
        score gain they would unlock if improved to target f*!
        """
        best_f = {}
        for (w, h, g), lst in self.by_shape.items():
            best_f[(w, h, g)] = lst[0]['f']
            best_f[(h, w, g)] = lst[0]['f']

        # Also compute monotonic best_f_le(w, h, g) = min_{w'<=w, h'<=h} best_f(w', h', g)
        holes = []
        for g in g_range:
            for w in w_range:
                for h in h_range:
                    if w > h or w * h + g > 340 or w * h + g < 24:
                        continue
                    # Current best brick fitting in (w, h) with surplus >= g
                    cur_f = 1.0
                    for w2 in range(2, w + 1):
                        for h2 in range(2, h + 1):
                            for g2 in range(g, g + 3):
                                fv = best_f.get((w2, h2, g2), 1.0)
                                if fv < cur_f:
                                    cur_f = fv
                    # Estimate neighbor smooth benchmark from (w, h+1, g), (w+1, h, g), (w, h, g-1)
                    nb = [best_f.get((w + dw, h + dh, g + dg), 1.0)
                          for dw, dh, dg in ((1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, -1))]
                    f_est = min(nb) if nb else 1.0
                    # Check symmetric 2-brick diagonal-kiss / touch impact for n = k^2 + 2g (k in w+h-2 .. w+h)
                    # AND single-brick impact for n = k^2 + g!
                    target_f = min(cur_f - 0.004, max(0.50, f_est))
                    impact_score = 0.0
                    impact_ns = []
                    for k in range(max(12, w + h - 2), min(32, w + h + 2)):
                        for S, ov_pen in ((2 * g, 0.0), (2 * g - 1, 0.0), (g, 0.0)):
                            n = k * k + S
                            if n in Ls and n <= 1000 and S < 2 * k + 1:
                                f_inc = Ls[n] - k
                                f_ref = leader_ref.get(n, Ls[n]) - k
                                # Weight lagging groups 2x!
                                if target_f < f_inc - 0.002:
                                    gain = (f_inc - target_f) / math.sqrt(n)
                                    if f_inc > f_ref + 0.001:
                                        gain *= 1.8
                                    impact_score += gain
                                    impact_ns.append(n)
                    if impact_score > 0.0005:
                        holes.append({
                            'w': w, 'h': h, 'g': g, 'N': w * h + g,
                            'cur_f': cur_f, 'target_f': target_f,
                            'gap': cur_f - target_f,
                            'impact_score': impact_score,
                            'n_cnt': len(set(impact_ns)),
                            'sample_ns': sorted(set(impact_ns))[:8],
                        })
        holes.sort(key=lambda d: (-d['impact_score'], d['N']))
        return holes


def load_best_csv() -> Path:
    cands = sorted(ROOT.glob('optimized-*.csv'))
    valid = [p for p in cands if p.with_suffix('.json').exists()]
    if not valid:
        raise FileNotFoundError('No optimized-*.csv with .json found')
    return min(valid, key=lambda p: max(float(v) for v in json.loads(p.with_suffix('.json').read_text())['scores']))


if __name__ == '__main__':
    best_p = load_best_csv()
    print('Loading best:', best_p.name, flush=True)
    cat = BrickCatalog()
    st = cat.harvest_all(best_p, include_zip=True, include_elites=True)
    print('Harvest stats:', st, flush=True)
    cat.save()
    print('Saved catalog to', cat.dir, flush=True)

    df = pd.read_csv(best_p)
    Ls = {}
    for n, grp in df.groupby('n'):
        arr = grp[['x', 'y', 'angle']].to_numpy()
        _, W, H = rect_bbox(arr)
        Ls[int(n)] = max(W, H)
    ref_raw = json.loads((DATA / 'leader_ref.json').read_text())
    ref = {int(k): float(v) for k, v in ref_raw.items()}

    holes = cat.find_pareto_holes(Ls, ref)
    print(f'\n=== TOP 25 HIGHEST-IMPACT PARETO BRICK HOLES ({len(holes)} total) ===')
    for h in holes[:25]:
        print(f"  ({h['w']:2d}x{h['h']:2d} g={h['g']:2d} N={h['N']:3d}) cur_f={h['cur_f']:.4f} tgt={h['target_f']:.4f} gap={h['gap']:+.4f} impact={h['impact_score']:.5f} ({h['n_cnt']} ns: {h['sample_ns']})")
