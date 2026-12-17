import os,sys
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_7\anchor']
from anchored import *
from collections import Counter
from anchored import _greedy_delete_overlaps,_dominant_angle
def pick(n,by,Ls):
    # Exhaustive screen of oriented primary-Pareto brick pairs; trial best DK per lagger.
    m=math.isqrt(n); S=n-m*m
    if S<1 or m<8:return []
    fc=Ls[n]-m-.0003
    out=[]
    for g in range(1,(S+2)//2+1):
        for a in by.get(g,[]):
            if a['f']>fc:break
            w,h=a['w'],a['h']
            if w>=m or h>=m:continue
            for ct in (0,1,2):
                gg=S+ct-g
                if gg<g:continue
                for b in by.get(gg,[]):
                    if b['f']>fc:break
                    x,y=b['w'],b['h']
                    dx,dy=w+x-m,h+y-m
                    if x>=m or y>=m or not (-1<=dx<=3 and -1<=dy<=3):continue
                    f=max(a['f'],b['f'])
                    rank=f+.009*max(0,dx)*max(0,dy)+.005*(max(0,dx)+max(0,dy))+.012*ct
                    out.append((rank,a,b,ct))
    return sorted(out,key=lambda x:x[0])
def lband(Ls,n,ref,by):
    # Change L at assembly time, BEFORE all deletes and all masks; match by exact topology tag.
    m=math.isqrt(n); Lhi=Ls[n]-.0003
    eligible={g:[b for b in seq if b['f']<=Lhi-m] for g,seq in by.items()}
    orig=gen_family2_lband(n,Ls[n],eligible,2)
    if not orig:return None
    hi=gen_family2_lband_try(n,Ls[n],eligible,8,Lhi)
    for q0,m0,a0,t0 in orig:
        for q,mk,a,t in hi:
            if t!=t0:continue
            _,w,h=rect_bbox(q0)
            lo=max(max(w,h),ref[n]-.003)
            if lo>Lhi:continue
            return {'tag':t,'Llo':lo,'Lhi':Lhi,'n':n,'Linc':Ls[n],'Lref':ref[n]},[(align(q0,Lhi),Lhi,m0,'control'),(q,Lhi,mk,'anchored')]
def gen_variant():
    import inspect
    f=(D/'family_search.py').read_text(encoding='utf-8-sig')
    g=f[f.index('def gen_family2_lband('):f.index('# FAMILY 3:')]
    g=g.replace('def gen_family2_lband(', 'def gen_family2_lband_try(').replace('max_cands: int = 24','max_cands: int = 24, L_try=None').replace('L = float(m) + fp','L = max(float(m)+fp, float(L_try))')
    assert 'L = max(' in g
    exec(g,globals())
def main():
    src,ref,Ls,cat=data();by=cat.oriented_pareto_by_g()
    gen_variant();stats=Counter()
    ns=sorted((n for n in Ls if (Ls[n]-ref[n])/math.sqrt(n)>1e-6),key=lambda n:(ref[n]-Ls[n])/math.sqrt(n))
    print('counts',len(ns),[(d,sum((Ls[n]-ref[n])/math.sqrt(n)>d for n in ns)) for d in (1e-5,1e-6,1e-7,1e-8)])
    with (H/'screen.jsonl').open('w') as f:
        for rank,n in enumerate(ns,1):
            if (R/'STOP.txt').exists():break
            pairs=pick(n,by,Ls)
            stats['checked']+=1
            rec={'rank':rank,'n':n,'gap':(Ls[n]-ref[n])/math.sqrt(n),'pairs':len(pairs)}
            for name in ['DK','LBND']:
                cand=None
                if name=='DK':
                    for _,a,b,ct in pairs[:2]:
                        cand=trial(n,a,b,ref,Ls,ct)
                        if cand:break
                else:
                    cand=lband(Ls,n,ref,by)
                if cand is not None:
                    meta,B=cand
                    M=[metric(q,L) for q,L,m,t in B]
                    if max(m[2] for m in M)>1e-5:
                        stats[name+'wall']+=1;continue
                    rec[name]={**meta,'metrics':M}
                    stats[name+'tested']+=1
                    if M[1][0]<M[0][0]-1e-8:stats[name+'better']+=1
                    elif M[1][0]>M[0][0]+1e-8:stats[name+'worse']+=1
                    else:stats[name+'equal']+=1
                    if M[1][0]<.08 or rank<10:
                        st=name+str(n)
                        np.savez(H/(st+'.npz'),P=np.stack([q for q,L,m,t in B]),L=[L for q,L,m,t in B],masks=np.stack([m for q,L,m,t in B]))
            f.write(json.dumps(rec)+'\n');f.flush()
            if rank%20==0:print(rank,stats)
    print(stats)
if __name__=='__main__': main()

