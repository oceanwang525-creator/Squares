"""Read-only monotonic board/cache/elite sync helper for Squares v20 Desktop App.

Pulls any strictly newer dual-certified optimized-*.csv/.json (valid==[1000,1000] & SHA256 exact)
plus checked-*.jsonl union cache and newer .elite_archive files from the sibling research workspace
into D:\\Squares without interrupting any running GPU/CPU process.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESEARCH_ROOT = Path(os.environ.get(
    'SQUARES_RESEARCH_ROOT',
    str(Path.home() / '.gemini' / 'antigravity' / 'scratch' / 'Squares'),
))


def _atomic_write(dst: Path, data: bytes):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f'.sync-{uuid.uuid4().hex}.tmp'
    with tmp.open('wb') as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def _find_best_book(root: Path):
    best = None
    if not root.is_dir():
        return None
    for jf in root.glob('optimized-*.json'):
        csv_p = jf.with_suffix('.csv')
        if not csv_p.is_file():
            continue
        try:
            meta = json.loads(jf.read_bytes())
            ss = [D(v) for v in meta['scores']]
            if len(ss) == 2 and meta.get('valid') == [1000, 1000]:
                sc = max(ss)
                if best is None or sc < best[2]:
                    best = (csv_p, meta, sc)
        except Exception:
            continue
    return best


def sync_once() -> dict:
    report = dict(ok=True, updated=False, message='已是最新双认证成绩板', added_cache=0, updated_elites=0)
    if not RESEARCH_ROOT.is_dir() or RESEARCH_ROOT.resolve() == ROOT.resolve():
        report['message'] = '未找到外部研究副本，当前已是独立离线模式'
        return report

    src_best = _find_best_book(RESEARCH_ROOT)
    dst_best = _find_best_book(ROOT)
    if src_best is None:
        report['message'] = '研究副本中暂无有效双认证板'
        return report

    s_csv, s_meta, s_sc = src_best
    s_bytes = s_csv.read_bytes()
    if hashlib.sha256(s_bytes).hexdigest() != s_meta.get('sha256'):
        report['ok'] = False
        report['message'] = f'跳过校验中文件: {s_csv.name}'
        return report

    # Union-merge checked-*.jsonl caches first so official verification is always instant
    src_entries = {}
    for cf in (RESEARCH_ROOT / '.public-merge-inputs').glob('checked-*.jsonl'):
        try:
            for ln in cf.read_text(encoding='utf-8').splitlines():
                if ln.strip():
                    k, v = json.loads(ln)
                    src_entries[k] = v
        except Exception:
            continue
    for dst_cf in (ROOT / '.public-merge-inputs').glob('checked-*.jsonl'):
        try:
            cur = {}
            for ln in dst_cf.read_text(encoding='utf-8').splitlines():
                if ln.strip():
                    k, v = json.loads(ln)
                    cur[k] = v
            added = 0
            for k, v in src_entries.items():
                if k not in cur:
                    cur[k] = v
                    added += 1
            if added > 0:
                payload = ''.join(json.dumps([k, v]) + '\n' for k, v in cur.items()).encode('utf-8')
                _atomic_write(dst_cf, payload)
                report['added_cache'] = max(report['added_cache'], added)
        except Exception:
            continue

    if dst_best is None or s_sc < dst_best[2]:
        _atomic_write(ROOT / s_csv.name, s_bytes)
        _atomic_write(ROOT / s_csv.with_suffix('.json').name, s_csv.with_suffix('.json').read_bytes())
        gain = float(dst_best[2] - s_sc) if dst_best else 0.0
        report['updated'] = True
        report['old'] = dst_best[0].name if dst_best else None
        report['new'] = s_csv.name
        report['gain'] = gain
        report['message'] = f'已同步最新双认证板 {s_csv.name} (降分 -{gain:.7f})'

    # Refresh newer elite archives
    src_el = RESEARCH_ROOT / '.elite_archive'
    dst_el = ROOT / '.elite_archive'
    if src_el.is_dir():
        dst_el.mkdir(exist_ok=True)
        cnt = 0
        for fp in src_el.glob('n_*.npz'):
            dp = dst_el / fp.name
            try:
                if not dp.exists() or (fp.stat().st_mtime > dp.stat().st_mtime + 2.0 and fp.stat().st_size >= dp.stat().st_size * 0.85):
                    _atomic_write(dp, fp.read_bytes())
                    cnt += 1
            except Exception:
                continue
        report['updated_elites'] = cnt

    return report


if __name__ == '__main__':
    print(json.dumps(sync_once(), ensure_ascii=False))
