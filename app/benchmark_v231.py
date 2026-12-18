"""CPU-only seed diversity probe. No publication or score claims."""
from pathlib import Path
import sys
from collections import Counter
import json
import hashlib
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
import hyper_desktop_engine
from cert_publish import _parse_block, split, key, CACHE_PATHS, transport
from v231_search import AdaptivePlan, generate
from v23_search import parents_for
from v23_periodic import _same, _index

TARGETS = (602,853,636,582,997,585,637,640,371,800,687,635,698,751)


class Snapshot:
    def __init__(self, path):
        raw = path.read_bytes()
        self.meta = json.loads(path.with_suffix('.json').read_bytes())
        assert self.meta['valid'] == [1000,1000] and hashlib.sha256(raw).hexdigest() == self.meta['sha256']
        cache = {}
        for f in CACHE_PATHS:
            cache.update(json.loads(line) for line in f.read_bytes().splitlines() if line.strip())
        blocks = split(raw.decode('utf8'))
        self.gs = {i:_parse_block(q) for i,q in enumerate(blocks,1)}
        self.Ls = {i:max(float(cache[key(q)]),float(cache[key(t)]))
                   for i,(q,t) in enumerate(zip(blocks,split(transport(raw.decode('utf8')))),1)}


def main():
    path = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / 'optimized-22.058376933571399.csv'
    bm = Snapshot(path)
    print(path.name, bm.meta['sha256'])
    plan = AdaptivePlan()
    totals = Counter()
    for n in TARGETS:
        base = parents_for('periodic',n,bm,{},None)
        old = generate('periodic',n,bm.Ls[n],base,(),False,132)
        indices = [_index(q) for q in old]
        plan.visits['periodic',n] = 2
        plan.remember('periodic',n,old,0)
        for name in ('repeat','rotate','seam'):
            route = 'seam' if name=='seam' else 'periodic'
            args = (base,(),False) if name=='repeat' else plan.prepare(route,n,bm,{},None)
            start = time.monotonic()
            qs = generate(route,n,bm.Ls[n],*args,271)
            elapsed = time.monotonic()-start
            fresh = sum(not any(_same(q,t) for t in indices) for q in qs)
            print(n,name,fresh,len(qs),round(elapsed,3))
            totals[name+'_fresh'] += fresh
            totals[name+'_total'] += len(qs)
            totals[name+'_ms'] += round(1000*elapsed)
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
