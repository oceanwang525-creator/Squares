"""Safe cross-machine GitHub sync helper (never exceeds 90MB, never force-pushes main).

Protocol:
  1. Checks local git repo & finds git binary (PATH or portable MinGit).
  2. Fetches origin (`git fetch origin`).
  3. Checks if `origin/main` has newer certified `optimized-*.csv` or `.public-merge-inputs/eligible-cycle-*.csv`;
     if so, extracts remote winners and runs official 1000x2 union merge via CertifiedBookManager!
  4. Stages ONLY lightweight deliverables (< 90 MB) — NEVER `_official_metric.py`, NEVER huge binary dumps.
  5. Commits and pushes to `origin main` if fast-forwardable, else `origin HEAD:codex-overnight`.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / '.public-merge-inputs'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(DATA), str(ROOT), str(ROOT / '.cert-runtime'), str(ROOT / '.optimization-deps')]

MAX_FILE_BYTES = 90 * 1024 * 1024  # 90 MB strict safety margin under GitHub's 100 MB red line


def find_git() -> str:
    g = shutil.which('git')
    if g:
        return g
    mingit = ROOT.parent / '_tools' / 'mingit' / 'cmd' / 'git.exe'
    if mingit.is_file():
        return str(mingit)
    raise RuntimeError('git executable not found')


def run_git(git_bin: str, args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env['GIT_TERMINAL_PROMPT'] = '0'
    return subprocess.run(
        [git_bin, '-C', str(ROOT), *args],
        env=env, text=True, capture_output=True, check=check,
    )


def merge_remote_winners(git_bin: str) -> bool:
    """Check if origin/main has newer optimized-*.csv not yet in our local best; union-merge winners."""
    from cert_publish import CertifiedBookManager, find_best_book
    from score_union import split
    import numpy as np

    r = run_git(git_bin, ['ls-tree', '-r', '--name-only', 'origin/main'], check=False)
    if r.returncode != 0:
        return False
    remote_files = r.stdout.splitlines()
    remote_opt = [f for f in remote_files if f.startswith('optimized-') and f.endswith('.csv')]
    local_best_p, _, local_worse = find_best_book()
    remote_only = [f for f in remote_opt if not (ROOT / f).exists()]
    if not remote_only:
        return False

    # Find best remote optimized-*.csv by filename (lower score = better)
    remote_only.sort()
    best_rem = remote_only[0]
    print(f'[sync] Found remote book {best_rem}; checking for remote per-group wins...', flush=True)
    blob = subprocess.run(
        [git_bin, '-C', str(ROOT), 'show', f'origin/main:{best_rem}'],
        capture_output=True, check=True,
    ).stdout.decode('utf8')
    rem_blocks = split(blob)
    mgr = CertifiedBookManager()
    cands = []
    for n in range(1, 1001):
        if rem_blocks[n - 1] != mgr.raw_blocks[n - 1]:
            lines = rem_blocks[n - 1].splitlines()[1:]
            arr = np.array([row.split(',')[3:] for row in lines], dtype=np.float64)
            cands.append((n, arr, f'remote_{best_rem[:20]}'))
    if not cands:
        return False
    print(f'[sync] Testing {len(cands)} differing remote groups via official 1000x2 certifier...', flush=True)
    rep = mgr.try_certify_and_publish(cands, gen_tag='remote-union', cascade_lshell=True, polish_cascade=False)
    return rep is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--message', '-m', required=True, help='Git commit message')
    ap.add_argument('--dry-run', action='store_true', help='Stage/check only, do not push')
    ap.add_argument('--branch', default='codex-overnight', help='Fallback branch if origin/main diverged')
    args = ap.parse_args()

    git_bin = find_git()
    print(f'[sync] Using git: {git_bin}', flush=True)

    # 1. Fetch origin (ignore failure if offline)
    f_res = run_git(git_bin, ['fetch', 'origin'], check=False)
    if f_res.returncode == 0:
        print('[sync] git fetch origin OK', flush=True)
        merge_remote_winners(git_bin)
    else:
        print(f'[sync] git fetch warning: {f_res.stderr.strip()}', flush=True)

    # 2. Collect safe files to stage (never _official_metric.py, never > 90MB, never large npz dumps,
    #    and ONLY the single latest best optimized-*.csv + .json to avoid bloating git with intermediate 28MB CSVs!)
    from cert_publish import find_best_book
    best_csv_path, _, _ = find_best_book()
    best_csv_name = best_csv_path.name
    best_json_name = best_csv_path.with_suffix('.json').name
    print(f'[sync] Latest certified best book: {best_csv_name}', flush=True)

    stage_paths = []
    st = run_git(git_bin, ['status', '--porcelain', '-uall']).stdout.splitlines()
    for line in st:
        if len(line) < 4:
            continue
        code = line[:2]
        rel = line[3:].strip().strip('"')
        if '->' in rel:
            rel = rel.split('->')[-1].strip().strip('"')
        # NEVER commit CRLF-adjusted _official_metric.py or lock/pid/log/tmp files
        if '_official_metric.py' in rel or rel.endswith(('.tmp', '.partial', '.lock', '.pid', '.log')):
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        sz = p.stat().st_size
        if sz > MAX_FILE_BYTES:
            print(f'[sync] SKIPPING oversized file ({sz/1e6:.1f} MB > 90 MB): {rel}', flush=True)
            continue
        # Only stage lightweight code/summaries from scratch_codex (skip raw binary stone npz dumps!)
        if rel.startswith('scratch_codex/'):
            if p.suffix in ('.py', '.cu', '.json', '.md', '.txt', '.ps1') and sz < 2 * 1024 * 1024:
                stage_paths.append(rel)
            continue
        # Stage ONLY the single best optimized-*.csv/.json, lightweight eligible-cycle-codex CSVs,
        # rd_evolution_log, stepping-stone snapshots, and production code
        if (
            rel == 'rd_evolution_log.md'
            or rel in (best_csv_name, best_json_name)
            or rel.startswith('.public-merge-inputs/eligible-cycle-codex-')
            or rel.startswith('.public-merge-inputs/experimental-stepping-stones/')
            or (rel.startswith(('.public-merge-inputs/', 'app/')) and p.suffix in ('.py', '.cu', '.ps1', '.json'))
            or (rel.startswith('.public-merge-inputs/checked-') and p.suffix == '.jsonl')
            or rel in ('run.py',)
        ):
            stage_paths.append(rel)

    if not stage_paths:
        print('[sync] Nothing new to stage/commit.', flush=True)
        return

    print(f'[sync] Staging {len(stage_paths)} safe files:', stage_paths[:15], flush=True)
    for rel in stage_paths:
        run_git(git_bin, ['add', '--', rel])

    # Verify staged diff exists
    diff_chk = run_git(git_bin, ['diff', '--cached', '--quiet'], check=False)
    if diff_chk.returncode == 0:
        print('[sync] No staged changes to commit.', flush=True)
        return

    if args.dry_run:
        print('[sync] --dry-run: skipping commit & push.', flush=True)
        return

    # Configure local user if missing
    if run_git(git_bin, ['config', 'user.name'], check=False).returncode != 0:
        run_git(git_bin, ['config', 'user.name', 'Antigravity Overnight Solver'])
        run_git(git_bin, ['config', 'user.email', 'solver@local'])

    c_res = run_git(git_bin, ['commit', '-m', args.message], check=False)
    if c_res.returncode != 0:
        print(f'[sync] commit failed: {c_res.stderr}', flush=True)
        sys.exit(1)
    print(f'[sync] Committed: {c_res.stdout.strip().splitlines()[0]}', flush=True)

    # 3. Try fast-forward push to origin main; if rejected (diverged), push to fallback branch (NEVER force main!)
    p_main = run_git(git_bin, ['push', 'origin', 'HEAD:main'], check=False)
    if p_main.returncode == 0:
        print('[sync] Pushed cleanly to origin/main!', flush=True)
    else:
        print(f'[sync] origin/main not fast-forward ({p_main.stderr.strip()[:120]}); pushing to origin/{args.branch}...', flush=True)
        p_fb = run_git(git_bin, ['push', '-u', 'origin', f'HEAD:{args.branch}'], check=False)
        if p_fb.returncode == 0:
            print(f'[sync] Pushed cleanly to origin/{args.branch}!', flush=True)
        else:
            print(f'[sync] Push failed: {p_fb.stderr}', flush=True)
            sys.exit(1)


if __name__ == '__main__':
    main()
