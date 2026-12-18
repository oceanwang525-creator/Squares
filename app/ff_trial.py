"""Bounded local comparison. Default produces a CPU report only.
--send submits matched packs to one already-running v23.1 desktop process.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from hyper_desktop_engine import HANDOFF_DIR, ELITE_DIR, _stop_requested
from benchmark_v231 import Snapshot
from cert_publish import find_best_book
from ff_fusion import native, fuse, bank_file
from v231_seam import generate_seam
from v231_search import AdaptivePlan, forge_source, timed_generate
from v23_periodic import periodic_donor_ids
import numpy as np

LOG = ROOT/'app'/'solver_live.log'
PID = ROOT/'app'/'solver.pid'
SIZES = (459,587,370,492,602,997,635,751,644,749,697,735)


def parents(bm,n):
    items = [bm.gs[n]]
    archive = ELITE_DIR/f'n_{n}.npz'
    if archive.exists():
        # Copy before reading, so the live solver remains free to update it.
        import io
        with np.load(io.BytesIO(archive.read_bytes()),allow_pickle=False) as data:
            for q,gap in zip(data['arrs'],data['gaps']):
                if gap <= .006 and len(items)<6:
                    items.append(q)
    return items


def candidate_pair(bm,bank,n,seed,bridge=None):
    L = bm.Ls[n]
    pools = parents(bm,n)
    start = time.perf_counter()
    raw = []
    for family in ('motif_step_surgical','cross_elite_graft','motif_param_evolve'):
        samples = (bridge.generate(n,family,12,seed,pools) if bridge is not None
                   else native(bank,n,family,12,seed,pools))
        raw.extend(samples)
    generated = time.perf_counter()
    ff = fuse(bm.gs[n],L,raw,seed)
    finished = time.perf_counter()
    donors = [bm.gs[n]]+[bm.gs[i] for i in periodic_donor_ids(n,bm.Ls)]
    base = generate_seam(n,L,donors,seconds=.85,seed=seed)
    done = time.perf_counter()
    meta = dict(n=n, seed=seed, side=L, parents=len(pools), generated=len(raw),
                fused=len(ff), seam=len(base), generate_s=generated-start,
                hybrid_s=finished-start, seam_s=done-finished)
    k = min(len(ff),len(base),8)
    return meta, {'f':ff[:k], 's':base[:k]}


def check_session(identity):
    if (_stop_requested() or PID.read_bytes()!=identity or
            identity.decode().splitlines()[2]!='both'):
        raise RuntimeError('Solver changed or stopped')


def send_batch(batch, identity, out):
    supplied = set()
    try:
        _send_batch(batch, identity, out, supplied)
    finally:
        # Also collect packs if the desktop was stopped mid-trial.
        for name in supplied:
            fp = HANDOFF_DIR/name
            if fp.exists():
                fp.rename(out.path/name)


def _send_batch(batch, identity, out, supplied):
    check_session(identity)
    HANDOFF_DIR.mkdir(exist_ok=True)
    pending = set()
    # A maximum of three matched groups per polling interval.
    offset = LOG.stat().st_size
    with tempfile.TemporaryDirectory(dir=HANDOFF_DIR) as tmp:
        for name,n,qs in batch:
            check_session(identity)
            fp = HANDOFF_DIR/(name+'.npz')
            pack = Path(tmp)/fp.name
            np.savez(pack,n=n,arrs=np.asarray(qs,dtype='<f8'))
            if fp.exists():
                raise FileExistsError(fp)
            pack.rename(fp)
            supplied.add(fp.name)
            pending.add(fp.name)
        deadline = time.monotonic()+100
        while pending:
            check_session(identity)
            with LOG.open('rb') as log:
                log.seek(offset)
                data = log.read().decode('utf8','replace')
            for filename in sorted(pending):
                ack = re.search(r'\[HANDOFF-5090\] '+re.escape(filename)+
                                r' n=\s*(\d+) cands=(\d+) best_dL=([+\-.\d]+)',data)
                if ack:
                    out(dict(file=filename,n=int(ack[1]),k=int(ack[2]),dL=float(ack[3])))
                    pending.remove(filename)
                    # Archive only the uniquely named files that this trial supplied.
                    # On Windows the consumer may hold the final NpzFile open briefly.
                    for attempt in range(12):
                        try:
                            (HANDOFF_DIR/filename).rename(out.path/filename)
                            supplied.remove(filename)
                            break
                        except PermissionError:
                            if attempt==11:
                                raise
                            time.sleep(.2)
            if pending and time.monotonic()>=deadline:
                raise TimeoutError(f'Unconfirmed handoff: {pending}')
            if pending:
                time.sleep(1)


def repeat_cpu(bm, source, sizes, times, out):
    """Exercise the desktop worker code with one snapshot of live elites."""
    plan = AdaptivePlan(source=source)
    elites = {n:[(0.,q) for q in parents(bm,n)[1:]] for n in sizes}
    rows = []
    for i in range(times):
        for j,n in enumerate(sizes):
            seed = 10100000+1000*i+n
            for route in (('forge','seam') if (i+j)%2 else ('seam','forge')):
                args = plan.prepare(route,n,bm,elites,None)
                qs,t = timed_generate(route,n,bm.Ls[n],*args,seed)
                rows.append(dict(n=n,seed=seed,route=route,k=len(qs),seconds=t))
    (out.path/'cpu_comp.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    for route in ('forge','seam'):
        arm = [x for x in rows if x['route']==route]
        elapsed = sum(x['seconds'] for x in arm)
        total = sum(x['k'] for x in arm)
        out(dict(route=route,batches=len(arm),count=total,seconds=elapsed,
                 candidates_per_second=total/elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--send',action='store_true')
    parser.add_argument('--limit',type=int,default=len(SIZES),choices=range(1,len(SIZES)+1))
    parser.add_argument('--board',type=Path)
    parser.add_argument('--native',action='store_true',help='Use a separately built and approved binary')
    parser.add_argument('--source',type=Path,default=forge_source())
    parser.add_argument('--cpu-repeat',type=int,choices=range(1,101),metavar='N',
                        help='Repeat the desktop CPU worker benchmark N times, without GPU handoff')
    args = parser.parse_args()
    if args.cpu_repeat and (args.send or args.native):
        parser.error('--cpu-repeat requires the offline Python worker')
    if not args.native and not args.source:
        parser.error('Specify the pinned FamilyForge checkout via --source')
    identity = PID.read_bytes() if args.send else None
    if args.send:
        check_session(identity)
    board = args.board or find_best_book()[0]
    bm = Snapshot(board)
    bridge = None
    if not args.native and not args.cpu_repeat:
        from ff_py_bridge import PyBridge
        bridge = PyBridge(args.source,bm.gs,bm.Ls)
    trial = hashlib.sha256(os.urandom(16)).hexdigest()[:6]
    folder = ROOT/'results'/'ff_trials'/trial
    folder.mkdir(parents=True)
    def out(row):
        print(json.dumps(row),flush=True)
        with (folder/'probe.jsonl').open('a',encoding='utf8') as log:
            log.write(json.dumps(row)+'\n')
    out.path = folder
    out(dict(trial=trial,board=board.name,sha256=bm.meta['sha256'],send=args.send, backend="native" if args.native else "numpy"))
    if args.cpu_repeat:
        return repeat_cpu(bm,args.source,SIZES[:args.limit],args.cpu_repeat,out)
    with tempfile.TemporaryDirectory() as tmp:
        bank = bank_file(bm.gs,Path(tmp)/'input.bank') if args.native else None
        batch = []
        for j,n in enumerate(SIZES[:args.limit]):
            if args.send:
                check_session(identity)
            meta, pair = candidate_pair(bm,bank,n,260000+n,bridge)
            out(meta)
            if args.send and len(pair['f']):
                for arm in ('fs' if j%2==0 else 'sf'):
                    name = f'{j%2 if arm=="f" else 1-j%2}{arm}{n:04d}{trial}'
                    batch.append((name,n,pair[arm]))
            if batch and (len(batch)>=6 or j+1==args.limit):
                send_batch(batch,identity,out)
                batch.clear()


if __name__=='__main__':
    main()
