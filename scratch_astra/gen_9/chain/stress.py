import os,sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
ROOT=r"d:\Square\Squares"
sys.path[:0]=[rf"{ROOT}\.public-merge-inputs",ROOT,rf"{ROOT}\.cert-runtime",rf"{ROOT}\.optimization-deps",rf"{ROOT}\scratch_astra\gen_9\chain"]
from macro import *
from corner_soc import _clearance,_serialize
from score_union import judge,transport
def main():
    db=np.loadtxt(base,delimiter=",",skiprows=1,usecols=(3,4,5))
    rows=[json.loads(x) for x in (HERE/'trials.jsonl').read_text().splitlines()]
    picks={}
    for e in sorted(rows,key=lambda z:z['score']):
        picks.setdefault(e['n'],e)
    print('topology tests',len(picks),base)
    for n,rec in list(picks.items())[:20]:
        if (HERE/'STOP').exists():break
        p,inc=case(db,n)
        f=np.load(HERE/f'chain{n}.npz',allow_pickle=False)
        q=f['Q'][0];mask=f['mask'][0]
        L=inc-.00075
        h=time.monotonic()
        w,E=relax(q,L,320)
        post=viol(w,L);sig=signatures(p,w)
        side=None;proof=None
        if post<.00002:
            v,side=_clearance(w)
            if side<=inc-.00020:
                raw=_serialize(v);proof=[judge((n,x))[1] for x in [raw,transport(raw)]]
                if all(x is not None and float(x)<=inc-.0002 for x in proof):
                    (HERE/f'macro_{n}.csv').write_bytes(raw.encode('utf8'))
        rec.update(probe_L=L,probe_res=post,probe_side=side,probe_d4=sig['d4'],probe_robust_edge=sig['edge_change'],proof=proof)
        with (HERE/'stress.jsonl').open('a') as out:out.write(json.dumps(rec)+'\n')
        if post<.001 and sig['d4']>.08 and sig['edge_change']>0:
            np.savez(HERE/f'hot{n}.npz',Q=w[None,:,:],mask=mask[None,:],masks=mask[None,:],L=np.array([L]),incumbent=inc)
        print('STRESS',n,'peak',post,'d4',sig['d4'],'robust',sig['edge_change'],'proof',proof,flush=True)
if __name__=='__main__':main()