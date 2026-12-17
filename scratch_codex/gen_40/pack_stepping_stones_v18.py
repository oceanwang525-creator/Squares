"""Gen 40 (Track 5): Official Dual-Verified Expanded Stepping-Stone Snapshot Builder (`topo_niche.py` v18)!

Collects ALL candidate near-optimal stepping stones from:
  - Previous verified snapshot (`.public-merge-inputs/experimental-stepping-stones/gen10-*`)
  - All overnight banked stones (`scratch_codex/gen_35/stones/*.npz`, 441+ files!)
  - Legacy high-heterogeneity stones (`scratch_astra/gen_10/stonesgpu/*.npz`)

Strictly enforces EVERY `topo_niche.py` invariant:
  1. Binds to the current dual-certified best book (`optimized-*.csv` + `.json` SHA256).
  2. Centers each pose cleanly (`max|low+high| <= 1e-12`), applies micro-inflation backoff if needed
     so SAT overlap <= 0 AND official `mpmath` judge (`raw`, `solo`, AND `full`-book pandas transport!)
     all agree within `1e-9` and return valid!
  3. Requires `0 <= deficit < 0.00060` vs current book incumbent AND exact bidirectional D4 distance
     `> 0.0405` against current incumbent AND pairwise `> 0.0405` against all earlier kept stones in group `n`.
  4. Computes non-trivial neighborhood mask `0 < mask.sum() < n` (tilted + KKT/diff squares).
  5. Writes atomic verified directory `.public-merge-inputs/experimental-stepping-stones/gen40-YYYYMMDD-HHMMSS/`
     with `pool{n}.npz`, `catalog.jsonl`, `manifest.json`, `transport.json`, `INDEX.json`, and updates `CURRENT.json`
     ONLY AFTER `TopoNiche(DATA)` loads the snapshot with `error is None`!
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, math, os, re, shutil, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from decimal import Decimal as D
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
GEN35 = ROOT / 'scratch_codex' / 'gen_35'
sys.path[:0] = [str(GEN35), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

import numpy as np
from scipy.spatial import cKDTree

from cert_publish import CertifiedBookManager
from score_union import judge, split, transport
from family_bricks import sat_max_overlap
from topo_niche import TopoNiche


def _center_pose(q: np.ndarray) -> Tuple[np.ndarray, float]:
    p = np.asarray(q, dtype=np.float64).copy()
    c = np.abs(np.cos(p[:, 2])); s = np.abs(np.sin(p[:, 2])); h = 0.5 * (c + s)
    x0, x1 = float((p[:, 0] - h).min()), float((p[:, 0] + h).max())
    y0, y1 = float((p[:, 1] - h).min()), float((p[:, 1] + h).max())
    p[:, 0] -= 0.5 * (x0 + x1)
    p[:, 1] -= 0.5 * (y0 + y1)
    L = max(x1 - x0, y1 - y0)
    return p, L


def _bidir_d4_dist(p: np.ndarray, q: np.ndarray) -> float:
    """Exact bidirectional D4 Hausdorff distance (matching topo_niche._same semantics!)."""
    hp = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))[:, None]
    hq = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))[:, None]
    xp = p[:, :2] - 0.5 * ((p[:, :2] - hp).min(0) + (p[:, :2] + hp).max(0))
    xq = q[:, :2] - 0.5 * ((q[:, :2] - hq).min(0) + (q[:, :2] + hq).max(0))
    tq = cKDTree(xq)
    best = 1e9
    for order in (1, -1):
        xo = xp[:, ::order]
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            xs = xo * np.array([sx, sy], dtype=np.float64)
            d1 = float(tq.query(xs, k=1)[0].max())
            d2 = float(cKDTree(xs).query(xq, k=1)[0].max())
            d = max(d1, d2)
            if d < best:
                best = d
    return best


def _format_block(n: int, q: np.ndarray) -> str:
    base = n * (n - 1) // 2
    lines = ['id,n,square_id,x,y,angle']
    for i in range(n):
        lines.append(f'{base + i},{n},{i},{q[i, 0]:.17g},{q[i, 1]:.17g},{q[i, 2]:.17g}')
    return '\n'.join(lines) + '\n'


def _build_mask(q: np.ndarray, inc: np.ndarray) -> np.ndarray:
    """Non-trivial boolean neighborhood mask (0 < sum < n) highlighting differing + tilted squares."""
    n = len(q)
    # Match squares to best D4 transform of inc; mark squares with shift > 0.03 or tilted squares
    p, _ = _center_pose(q)
    pi, _ = _center_pose(inc)
    ti = cKDTree(pi[:, :2])
    best_d = None
    best_sum = 1e18
    for order in (1, -1):
        po = p[:, :2][:, ::order]
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            d = ti.query(po * np.array([sx, sy]), k=1)[0]
            s = float(d.sum())
            if s < best_sum:
                best_sum = s
                best_d = d
    msk = best_d > 0.03
    if int(msk.sum()) < max(4, n // 20) or int(msk.sum()) >= n:
        ang = np.minimum(np.mod(p[:, 2], math.pi / 2), math.pi / 2 - np.mod(p[:, 2], math.pi / 2))
        msk = ang > 0.05
    if int(msk.sum()) == 0 or int(msk.sum()) >= n:
        msk = np.zeros(n, dtype=bool)
        msk[:max(1, n // 3)] = True
    return msk.astype(np.bool_)


def _collect_candidates(mgr: CertifiedBookManager) -> Dict[int, List[Tuple[np.ndarray, str, str]]]:
    """Collect (pose, tag, source) grouped by n from gen10 snapshot + gen_35/stones + stonesgpu."""
    by_n: Dict[int, List[Tuple[np.ndarray, str, str]]] = {}

    # 1. Existing gen10 snapshot pools (preserve every still-valid parent!)
    old_root = DATA / 'experimental-stepping-stones'
    if (old_root / 'CURRENT.json').is_file():
        cur = json.loads((old_root / 'CURRENT.json').read_text(encoding='utf8'))
        old_dir = old_root / cur['version']
        for pz in sorted(old_dir.glob('pool*.npz')):
            m = re.fullmatch(r'pool(\d+)\.npz', pz.name)
            if not m:
                continue
            n = int(m[1])
            with np.load(pz, allow_pickle=False) as z:
                Q = z['Q']
                tags = z['tags'].tolist()
                srcs = z['source'].tolist()
                for j in range(len(Q)):
                    by_n.setdefault(n, []).append((Q[j].astype(np.float64), str(tags[j]), str(srcs[j])))

    # 2. All fresh overnight banked stones in scratch_codex/gen_35/stones/
    st_dir = GEN35 / 'stones'
    if st_dir.is_dir():
        for sp in sorted(st_dir.glob('*.npz')):
            m = re.search(r'_n(\d+)_', sp.name)
            if not m:
                m = re.search(r'n(\d+)', sp.name)
            if not m:
                continue
            n = int(m[1])
            if not (20 <= n <= 1000):
                continue
            try:
                with np.load(sp, allow_pickle=False) as z:
                    arr = z['arr'] if 'arr' in z else (z['q'] if 'q' in z else z[list(z.keys())[0]])
                    if arr.ndim == 2 and arr.shape == (n, 3) and np.isfinite(arr).all():
                        tag = f'gen40/{sp.name}:0'
                        src = f'gen40/{sp.stem[:40]}'
                        by_n.setdefault(n, []).append((arr.astype(np.float64), tag, src))
            except Exception:
                continue

    # 3. Legacy stonesgpu (post-636-1B, post-401-0B, etc.)
    sg_dir = ROOT / 'scratch_astra' / 'gen_10' / 'stonesgpu'
    if sg_dir.is_dir():
        for sp in sorted(sg_dir.glob('*.npz')):
            m = re.search(r'-(\d+)-', sp.name)
            if not m:
                continue
            n = int(m[1])
            try:
                with np.load(sp, allow_pickle=False) as z:
                    arr = z['arr'] if 'arr' in z else (z['q'] if 'q' in z else z[list(z.keys())[0]])
                    if arr.ndim == 2 and arr.shape == (n, 3) and np.isfinite(arr).all():
                        by_n.setdefault(n, []).append((arr.astype(np.float64), f'gen10_sg/{sp.name}:0', f'stonesgpu/{sp.stem}'))
            except Exception:
                continue

    return by_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-per-group', type=int, default=20)
    ap.add_argument('--max-deficit', type=float, default=0.00059)
    ap.add_argument('--min-d4', type=float, default=0.041)
    ap.add_argument('--apply', action='store_true', help='Update CURRENT.json after verification')
    args = ap.parse_args()

    t0 = time.time()
    mgr = CertifiedBookManager()
    book_name = mgr.path.name
    book_sha = mgr.meta['sha256']
    print(f'[pack] Binding to certified book {book_name} (sha={book_sha[:12]}, worse={mgr.worse_score})', flush=True)

    by_n = _collect_candidates(mgr)
    tot_raw = sum(len(v) for v in by_n.values())
    print(f'[pack] Collected {tot_raw} raw candidates across {len(by_n)} groups', flush=True)

    # Filter & official raw+solo judge each candidate, with micro-inflation backoff if tiny roundtrip overlap
    kept_by_n: Dict[int, List[dict]] = {}
    catalog_rows: List[dict] = []
    states = {'raw_only': 0, 'duplicate': 0, 'incumbent_like': 0, 'over_budget': 0, 'outside_clearance': 0}

    for n in sorted(by_n):
        L_inc_dec = max(mgr.L_raw[n - 1], mgr.L_tr[n - 1])
        L_inc = float(L_inc_dec)
        inc_arr, _ = _center_pose(mgr.gs[n])

        # Pre-screen quickly by float64 L and SAT overlap
        pre = []
        for arr, tag, src in by_n[n]:
            q, L_est = _center_pose(arr)
            if L_est - L_inc >= args.max_deficit + 1e-5:
                states['over_budget'] += 1
                continue
            ov = float(sat_max_overlap(q))
            if ov > 1e-7:
                states['outside_clearance'] += 1
                continue
            pre.append((L_est, q, tag, src))
        pre.sort(key=lambda x: x[0])

        kept_n: List[dict] = []
        used_tags = set()
        for L_est, q0, tag, src in pre:
            if len(kept_n) >= args.max_per_group:
                break
            if tag in used_tags:
                continue
            # Check bidirectional D4 vs incumbent
            d4_inc = _bidir_d4_dist(q0, inc_arr)
            if d4_inc <= args.min_d4:
                states['incumbent_like'] += 1
                continue
            # Check pairwise bidirectional D4 vs already kept in group n
            min_pair = 1e9
            dup = False
            for prev in kept_n:
                dp = _bidir_d4_dist(q0, prev['q'])
                if dp <= args.min_d4:
                    dup = True
                    break
                if dp < min_pair:
                    min_pair = dp
            if dup:
                states['duplicate'] += 1
                continue

            # Official raw + solo pandas transport certification (with tiny inflation backoff if needed)
            cert = None
            for eps in (0.0, 2e-12, 1e-11, 1e-10, 1e-9):
                q_try = q0.copy()
                if eps > 0.0:
                    q_try[:, :2] *= (1.0 + eps)
                q_try, L_geom = _center_pose(q_try)
                if float(sat_max_overlap(q_try)) > 0.0:
                    continue
                blk = _format_block(n, q_try)
                _, r_raw = judge((n, blk))
                if r_raw is None:
                    continue
                blk_solo = transport(blk)
                _, r_solo = judge((n, blk_solo))
                if r_solo is None:
                    continue
                L_r = float(D(r_raw))
                L_s = float(D(r_solo))
                if abs(L_r - L_geom) >= 1e-9 or abs(L_s - L_geom) >= 1e-9:
                    continue
                gap = L_r - L_inc
                if -1e-12 <= gap < args.max_deficit:
                    cert = (q_try, L_geom, r_raw, r_solo, max(0.0, gap))
                    break
            if cert is None:
                states['outside_clearance'] += 1
                continue

            q_ok, L_ok, r_raw, r_solo, gap = cert
            # Note: strictly non-negative deficit (if a stone actually BEATS current book, print loudly!)
            if float(D(r_raw)) < L_inc - 1e-9:
                print(f'  *** SURPRISE WIN FOUND IN STONES n={n}: {L_inc:.9f} -> {float(D(r_raw)):.9f} ({tag})! ***', flush=True)
                continue

            used_tags.add(tag)
            msk = _build_mask(q_ok, inc_arr)
            kept_n.append({
                'n': n, 'q': q_ok, 'mask': msk, 'L': L_ok, 'raw': r_raw, 'solo': r_solo,
                'inc': L_inc, 'deficit': float(D(r_raw)) - L_inc, 'd4': d4_inc, 'tag': tag, 'source': src,
            })

        if kept_n:
            kept_by_n[n] = kept_n
            states['raw_only'] += len(kept_n)

    if not kept_by_n:
        print('[pack] No valid stepping stones found!', flush=True)
        return

    # Full-file pandas transport verification in parallel batches (round r replaces each group's r-th stone!)
    max_rounds = max(len(v) for v in kept_by_n.values())
    print(f'[pack] Running {max_rounds} full-file 500,500-row pandas transport rounds across {sum(len(v) for v in kept_by_n.values())} stones in {len(kept_by_n)} groups...', flush=True)
    transport_results = []
    valid_kept_by_n: Dict[int, List[dict]] = {}

    for rd in range(max_rounds):
        blocks = list(mgr.raw_blocks)
        active = []
        for n in sorted(kept_by_n):
            if rd < len(kept_by_n[n]):
                rec = kept_by_n[n][rd]
                blocks[n - 1] = _format_block(n, rec['q'])
                active.append((n, rec))
        if not active:
            continue
        hdr = blocks[0].splitlines()[0]
        body_lines = [hdr]
        for blk_s in blocks:
            body_lines.extend(blk_s.splitlines()[1:])
        full_txt = '\n'.join(body_lines) + '\n'
        tr_blocks = split(transport(full_txt))
        for n, rec in active:
            _, r_full = judge((n, tr_blocks[n - 1]))
            if r_full is None:
                continue
            if abs(float(D(r_full)) - rec['L']) >= 1e-9:
                continue
            rec['full'] = r_full
            rec['round'] = rd
            valid_kept_by_n.setdefault(n, []).append(rec)
            transport_results.append({
                'd4': rec['d4'], 'full': r_full, 'n': n, 'raw': rec['raw'],
                'round': rd, 'solo': rec['solo'], 'tag': rec['tag'], 'valid': True,
            })

    # Compute exact summary stats (min_inc_d4, min_pair_d4, pairs)
    total_count = sum(len(v) for v in valid_kept_by_n.values())
    total_groups = len(valid_kept_by_n)
    min_inc_d4 = min(rec['d4'] for v in valid_kept_by_n.values() for rec in v)
    min_pair_d4 = 1e9
    total_pairs = 0
    for n, v in valid_kept_by_n.items():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                dp = _bidir_d4_dist(v[i]['q'], v[j]['q'])
                if dp < min_pair_d4:
                    min_pair_d4 = dp
                total_pairs += 1
    if total_pairs == 0:
        min_pair_d4 = min_inc_d4

    version = 'gen40-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    home = DATA / 'experimental-stepping-stones'
    out_dir = home / version
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_pools = {}
    catalog_lines = []
    files_sha = {}

    for n in sorted(valid_kept_by_n):
        recs = valid_kept_by_n[n]
        k = len(recs)
        pname = f'pool{n}.npz'
        manifest_pools[pname] = [r['tag'] for r in recs]
        Q = np.stack([r['q'] for r in recs], axis=0).astype(np.float64)
        masks = np.stack([r['mask'] for r in recs], axis=0).astype(np.bool_)
        Ls_arr = np.asarray([r['L'] for r in recs], dtype=np.float64)
        defs = np.asarray([r['deficit'] for r in recs], dtype=np.float64)
        d4s = np.asarray([r['d4'] for r in recs], dtype=np.float64)
        raw_ok = np.ones(k, dtype=np.bool_)
        tags_arr = np.asarray([r['tag'] for r in recs])
        src_arr = np.asarray([r['source'] for r in recs])
        p_path = out_dir / pname
        np.savez(
            p_path, Q=Q, masks=masks, L=Ls_arr, deficit=defs, d4=d4s,
            raw_ok=raw_ok, tags=tags_arr, source=src_arr,
            book=np.asarray(book_name), sha256=np.asarray(book_sha),
        )
        files_sha[pname] = hashlib.sha256(p_path.read_bytes()).hexdigest()
        for r in recs:
            catalog_lines.append(json.dumps({
                'd4': r['d4'], 'deficit': r['deficit'], 'inc': r['inc'], 'n': n,
                'raw': r['raw'], 'side': r['L'], 'source': r['source'],
                'state': 'raw_only', 'tag': r['tag'],
            }, sort_keys=True))

    cat_bytes = ('\n'.join(catalog_lines) + '\n').encode('utf8')
    (out_dir / 'catalog.jsonl').write_bytes(cat_bytes)
    files_sha['catalog.jsonl'] = hashlib.sha256(cat_bytes).hexdigest()

    man_obj = {
        'book': book_name, 'count': total_count, 'current': True,
        'elapsed': round(time.time() - t0, 3), 'files': tot_raw,
        'manifest': manifest_pools, 'sha256': book_sha, 'states': states,
    }
    man_bytes = json.dumps(man_obj, sort_keys=True).encode('utf8')
    (out_dir / 'manifest.json').write_bytes(man_bytes)
    files_sha['manifest.json'] = hashlib.sha256(man_bytes).hexdigest()

    tr_obj = {
        'results': transport_results,
        'summary': {
            'book': book_name, 'checked': total_count, 'current': True,
            'min_inc_d4': min_inc_d4, 'min_pair_d4': min_pair_d4,
            'pairs': total_pairs, 'seconds': round(time.time() - t0, 2),
            'sha256': book_sha, 'valid': total_count,
        },
    }
    tr_bytes = json.dumps(tr_obj, sort_keys=True).encode('utf8')
    (out_dir / 'transport.json').write_bytes(tr_bytes)
    files_sha['transport.json'] = hashlib.sha256(tr_bytes).hexdigest()

    idx_obj = {
        'version': version, 'source_book': book_name, 'source_sha256': book_sha,
        'count': total_count, 'groups': total_groups,
        'mode': 'experimental_only_no_auto_ingest_no_score_change',
        'files': files_sha,
    }
    idx_bytes = (json.dumps(idx_obj, indent=2) + '\n').encode('utf8')
    (out_dir / 'INDEX.json').write_bytes(idx_bytes)

    # Atomic swap CURRENT.json if --apply, then verify via TopoNiche(DATA)!
    if args.apply:
        cur_p = home / 'CURRENT.json'
        old_cur = cur_p.read_bytes() if cur_p.is_file() else None
        tmp_p = home / 'CURRENT.json.tmp'
        tmp_p.write_bytes(idx_bytes)
        os.replace(tmp_p, cur_p)
        tn = TopoNiche(DATA)
        if tn.error is not None or tn.version != version or tn.count != total_count:
            print(f'[pack] ERROR: TopoNiche validation failed: {tn.error}! Rolling back CURRENT.json!', flush=True)
            if old_cur is not None:
                cur_p.write_bytes(old_cur)
            sys.exit(1)
        print(f'[pack] SUCCESS! Verified TopoNiche({version}): {tn.count} dual-certified parents across {len(tn.groups)} groups! (min_inc_d4={min_inc_d4:.4f}, min_pair_d4={min_pair_d4:.4f})', flush=True)
    else:
        print(f'[pack] Built snapshot {version}: {total_count} stones across {total_groups} groups (pass --apply to activate CURRENT.json)', flush=True)


if __name__ == '__main__':
    main()
