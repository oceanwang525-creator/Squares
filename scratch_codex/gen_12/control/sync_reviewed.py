"""Publish only explicitly reviewed Squares artifacts; never force or stage user state."""
import argparse, hashlib, json, os, re, subprocess
from pathlib import Path
from decimal import Decimal
R=Path(__file__).resolve().parents[3]
D=Path(__file__).resolve().parent
REMOTE='https://github.com/oceanwang525-creator/Squares.git'
STOP=R/'STOP_CODEX.txt'
def git(*a, ok=(0,), raw=False):
    e=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    r=subprocess.run(['git','-c','core.autocrlf=false',*a],cwd=R,env=e,capture_output=True,timeout=240)
    if r.returncode not in ok:raise RuntimeError(f"git {a[0]}: "+r.stderr.decode('utf8','replace')[-3000:])
    return r if raw else r.stdout.decode('utf8').strip()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('files',nargs='*');a.add_argument('--message',default='Squares Gen 12: tested macro packing research')
    a.add_argument('--push',action='store_true');o=a.parse_args()
    if STOP.exists():raise SystemExit('stopped')
    if git('remote','get-url','origin')!=REMOTE or git('remote','get-url','--push','origin')!=REMOTE:raise ValueError('unexpected remote')
    if git('rev-parse','--show-toplevel').casefold()!=R.as_posix().casefold():raise ValueError('worktree mismatch')
    if git('diff','--cached','--name-only'):raise ValueError('do not reuse an occupied index')
    if o.push:git('fetch','origin')
    size=0
    for n in o.files:
        p=(R/n).resolve();k=p.relative_to(R.resolve()).as_posix()
        if p.is_symlink() or not p.is_file() or p.stat().st_size>90_000_000:raise ValueError(k)
        research=bool(re.fullmatch(r'scratch_codex/gen_[0-9]+/(?:[a-z0-9_]+/)*[a-zA-Z0-9_.-]+\.(?:py|ps1|md|json)',k))
        locked=any(x in k.split('/') for x in ('state','wins','near','output','raw','__pycache__'))
        score=re.fullmatch(r'optimized-[0-9]+\.[0-9]+\.csv',k)
        meta=re.fullmatch(r'optimized-[0-9]+\.[0-9]+\.json',k)
        if not ((research and not locked) or k=='rd_evolution_log.md' or score or meta or re.fullmatch(r'\.public-merge-inputs/checked-50edf5710346-1\.4\.1\.jsonl',k) or re.fullmatch(r'\.public-merge-inputs/eligible-cycle-codex-[a-zA-Z0-9_-]+\.csv',k)):raise ValueError(k)
        if score or meta:
            v=json.loads(p.with_suffix('.json').read_bytes())
            assert v['valid']==[1000,1000] and all(Decimal(x).is_finite() for x in v['scores'])
            assert digest(p.with_suffix('.csv'))==v['sha256']
        if research and re.search(rb'(?i)(?:github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)',p.read_bytes()):raise ValueError('possible secret in '+k)
        size+=p.stat().st_size
        git('add','--',k)
        if score and hashlib.sha256(git('show',':'+k,raw=True).stdout).hexdigest()!=digest(p):raise RuntimeError('Git altered score CSV bytes')
    if git('diff','--cached','--name-only'):
        git('-c','user.name=Squares automation','-c','user.email=squares-automation@users.noreply.github.com','commit','-m',o.message)
    if not o.push:
        print(json.dumps(dict(commit=git('rev-parse','HEAD'),bytes=size,pushed=False)));return
    if STOP.exists():raise SystemExit('stopped before push')
    branch='main'
    if git('merge-base','--is-ancestor','origin/main','HEAD',ok=(0,1),raw=True).returncode:
        branch='codex-overnight'
    r=git('push','--porcelain','origin',f'HEAD:refs/heads/{branch}',ok=(0,1),raw=True)
    if r.returncode and branch=='main' and any(b in r.stdout+r.stderr for b in (b'fetch first',b'non-fast-forward')):
        git('fetch','origin');branch='codex-overnight'
        r=git('push','--porcelain','origin',f'HEAD:refs/heads/{branch}',ok=(0,1),raw=True)
    if r.returncode:raise RuntimeError((r.stdout+r.stderr).decode('utf8','replace')[-2300:])
    print(json.dumps(dict(commit=git('rev-parse','HEAD'),bytes=size,pushed=True,branch=branch)))
if __name__=='__main__':main()


