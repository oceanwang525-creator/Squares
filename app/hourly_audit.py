"""Comprehensive 1-second read-only health & bottleneck auditor for Squares Offline Solver."""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '.public-merge-inputs'
APP = ROOT / 'app'
for _p in (DATA, ROOT, ROOT / '.cert-runtime', ROOT / '.optimization-deps'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def check_gpu() -> str:
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits', '-i', '0'],
            text=True, timeout=5,
        ).strip()
        return out
    except Exception as exc:
        return f'ERR: {exc}'


def best_certified():
    seed = 'optimized-22.067486159019166.csv'
    best_p, best_s = None, 1e9
    for p in ROOT.glob('optimized-*.csv'):
        jf = p.with_suffix('.json')
        if p.name <= seed and jf.exists():
            try:
                sc = max(float(v) for v in json.loads(jf.read_text(encoding='utf8'))['scores'])
                if sc < best_s:
                    best_s, best_p = sc, p
            except Exception:
                pass
    return best_p, best_s


def main():
    print(f'=== SQUARES HOURLY AUDIT ({time.strftime("%Y-%m-%d %H:%M:%S")}) ===')
    print(f'GPU (tempC, util%, memUsedMiB, memTotalMiB): {check_gpu()}')

    pid_f = APP / 'solver.pid'
    stop_f = ROOT / 'STOP.txt'
    log_f = APP / 'solver_live.log'
    if pid_f.exists():
        lines = [ln.strip() for ln in pid_f.read_text(encoding='utf8').splitlines() if ln.strip()]
        print(f'SOLVER_PID: ACTIVE ({lines}) | STOP.txt={stop_f.exists()}')
    else:
        print(f'SOLVER_PID: ABSENT | STOP.txt={stop_f.exists()}')

    if log_f.exists():
        st = log_f.stat()
        age_s = time.time() - st.st_mtime
        print(f'LOG_FILE: size={st.st_size:,} bytes | last_modified={age_s:.1f}s ago')
        # Read tail 4 MB for full current-hour/session telemetry
        with log_f.open('rb') as f:
            f.seek(max(0, st.st_size - 4 * 1024 * 1024))
            chunk = f.read().decode('utf8', errors='replace')
        all_lines = chunk.splitlines()
        # Find latest session start marker
        start_idx = 0
        for i, ln in enumerate(all_lines):
            if '启动离线求解器' in ln:
                start_idx = i
        sess = all_lines[start_idx:]
        non_round = [ln for ln in sess if not ln.startswith('round ')]
        print(f'SESSION_HEADER: {sess[0] if sess else "NONE"}')
        print(f'SESSION_TAIL_NON_ROUND: {non_round[-1] if non_round else "NONE"}')

        ep_re = re.compile(
            r'ep=(\d+)\s+n=\s*(\d+)\s+op=(\S+)\s+\(([\d.]+)s\)\s+dL=([+\-\d.]+)\s+inc_dL=([+\-\d.]+)\s+d4=([\d.]+)\s+gate=(\d+)/(\d+)'
        )
        op_cnt = Counter()
        op_sec = defaultdict(float)
        op_gate = Counter()
        op_pos_dL = Counter()
        n_cnt = Counter()
        wins = []
        bricks = []
        errs = []
        ep_first, ep_last = None, None
        for ln in non_round:
            m = ep_re.search(ln)
            if m:
                ep = int(m.group(1))
                n_val = int(m.group(2))
                op = m.group(3)
                sec = float(m.group(4))
                dL = float(m.group(5))
                gate_n = int(m.group(8))
                if ep_first is None:
                    ep_first = ep
                ep_last = ep
                op_cnt[op] += 1
                op_sec[op] += sec
                op_gate[op] += gate_n
                if dL > 0:
                    op_pos_dL[op] += 1
                n_cnt[n_val] += 1
            elif '>>> WIN' in ln or '>>> CASCADE' in ln:
                wins.append(ln.strip())
            elif 'LIVE BRICK FACTORY WIN' in ln:
                bricks.append(ln.strip())
            elif 'Traceback' in ln or 'error' in ln.lower() or 'warning' in ln.lower():
                errs.append(ln.strip())

        tot_eps = sum(op_cnt.values())
        tot_sec = sum(op_sec.values())
        print(f'SESSION_LOGGED_EPS: {tot_eps} (ep {ep_first}..{ep_last}) | logged_gpu_sec={tot_sec:.1f}s | wins={len(wins)} | brick_wins={len(bricks)} | errs/warns={len(errs)}')
        if tot_sec > 0:
            print('OPERATOR_BREAKDOWN (logged eps in current session tail):')
            for op, cnt in op_cnt.most_common():
                sec = op_sec[op]
                print(f'  {op:20s}: {cnt:4d} eps | {sec:6.1f}s ({100*sec/tot_sec:4.1f}%) | avg={sec/cnt:.2f}s | gates={op_gate[op]:3d} | dL>0={op_pos_dL[op]}')
        if n_cnt:
            print(f'TOP_VISITED_GROUPS: {n_cnt.most_common(10)}')
        if wins:
            print('SESSION_WINS:')
            for w in wins[-10:]:
                print(f'  {w}')
        if bricks:
            print('SESSION_BRICK_WINS:')
            for b in bricks[-8:]:
                print(f'  {b}')
        if errs:
            print('RECENT_ERRORS_OR_WARNINGS:')
            for e in errs[-8:]:
                print(f'  {e}')

    best_p, best_s = best_certified()
    print(f'BEST_CERTIFIED: {best_p.name if best_p else None} ({best_s:.15f})')

    st_f = ROOT / '.learner_state.json'
    if st_f.exists():
        st_j = json.loads(st_f.read_text(encoding='utf8'))
        print(f'LEARNER_STATE: ep={st_j.get("episodes")} | total_gain={st_j.get("total_gain", 0.0):.7f} | buckets={st_j.get("varL_buckets")}')

    # Compute exact Top-12 laggers vs leader_ref.json
    ref_f = DATA / 'leader_ref.json'
    if best_p and ref_f.exists():
        import numpy as np
        import pandas as pd
        from long_ipm import extent
        ref = {int(k): float(v) for k, v in json.loads(ref_f.read_text(encoding='utf8')).items()}
        df = pd.read_csv(best_p)
        laggers = []
        tot_gap = 0.0
        for n_val, g in df.groupby('n'):
            n_i = int(n_val)
            m_i = int(math.isqrt(n_i))
            if n_i == m_i * m_i or n_i not in ref:
                continue
            L_i = float(extent(g[['x', 'y', 'angle']].to_numpy(dtype=np.float64)))
            gap = (L_i - ref[n_i]) / math.sqrt(n_i)
            if gap > 1e-6:
                tot_gap += gap
                laggers.append((gap, n_i, L_i, ref[n_i], L_i - ref[n_i]))
        laggers.sort(reverse=True)
        print(f'GAP_VS_LEADER_REF: lag_groups={len(laggers)} | total_rem_gap={tot_gap:.6f}')
        print('TOP_12_LAGGERS:')
        for rank, (gap, n_i, L_i, r_i, dL_i) in enumerate(laggers[:12], 1):
            print(f'  #{rank:2d} n={n_i:4d} (S={n_i-int(math.isqrt(n_i))**2:2d}) inc={L_i:.6f} ref={r_i:.6f} dL={dL_i:+.6f} gap={gap:.6f}')


if __name__ == '__main__':
    main()
