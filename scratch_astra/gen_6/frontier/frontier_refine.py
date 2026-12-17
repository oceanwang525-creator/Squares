import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps',rf'{ROOT}\scratch_astra\gen_2\kkt']
import json,csv,time,math,hashlib,argparse
from pathlib import Path
from decimal import Decimal as D
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from score_union import header,judge,transport,split
import soc
P=Path(ROOT)
OUT=Path(__file__).resolve().parent
SOURCE=P/'optimized-22.065078151074303.csv'
def append(name,row):
    with (OUT/name).open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
def run_lp(p,L,rad,restoring=False):
    n=len(p); z=np.r_[p.ravel(),0.,0.,L]
    cs=soc.select(p,0.,0.,L,gap_cut=max(.004,9*rad))
    g,J,_=soc.ev(z,n,cs,0.,0.,False);J=J.tocsr()
    # The linear unit-box inequality is redundant if g/r >= column-norm of the row.
    mask=g/rad<np.asarray(abs(J).sum(axis=1)).ravel()+1e-10
    obj=np.zeros(len(z));obj[-1]=1.
    for method,to in [('highs-ipm',3.0),('highs-ds',1.0)]:
        lp=linprog(obj,-J[mask],g[mask]/rad,bounds=(-1.,1.),method=method,options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'time_limit':to})
        if lp.success:break
    if not lp.success:return None
    d=lp.x*rad;delta=float(-lp.fun*rad)
    lam=np.zeros(len(g));lam[mask]=-lp.ineqlin.marginals
    if restoring:pred=delta
    else:
        _,_,H=soc.ev(z,n,cs,0.,0.,False,lam=lam)
        pred=float(delta-.5*d@(H@d))
    return (delta,pred,d[:-3].reshape(n,3),method,int(mask.sum()))
def step(p,L,r,lp=None):
    x=run_lp(p,L,r) if lp is None else lp
    if x is None:return p,L,{'r':r,'accepted':False,'state':'lp_failed'}
    delta,pred,d,method,ncon=x
    if pred<1e-12:return p,L,dict(r=r,accepted=False,delta=delta,pred=pred,method=method,ncon=ncon)
    for rate in [1.,.45,.2]:
        q,Lq=soc.norm(p+rate*d)
        ov0=max(0.,soc.sat_max_overlap(q))
        for _ in range(4):
            o=max(0.,soc.sat_max_overlap(q))
            if o<5.e-14:break
            rest=run_lp(q,Lq,max(8.e-9, min(.012,4.*o)),True)
            if rest is None:break
            q,Lq=soc.norm(q+rest[2])
        if soc.sat_max_overlap(q)>.01:continue
        q,Lq=soc.check(q)
        if Lq<L-1.e-12 and soc.sat_max_overlap(q)<0.:
            return q,Lq,dict(r=r,accepted=True,delta=delta,pred=pred,method=method,ncon=ncon,gain=L-Lq,ov0=ov0,rate=rate)
    return p,L,dict(r=r,accepted=False,delta=delta,pred=pred,method=method,ncon=ncon)
def certify(n,q,orig_blocks,rank,stamp):
    q,L=soc.check(q)
    txt=header+''.join('%d,%d,%d,%s,%s,%s\n'%(n*(n-1)//2+i,n,i,repr(float(x)),repr(float(y)),repr(float(a))) for i,(x,y,a) in enumerate(q))
    s=[judge((n,t))[1] for t in (txt,transport(txt))]
    if not all(s):return None
    margin=min(D(a)-D(b) for a,b in zip(orig_blocks,s))
    if margin<=D('1e-9'):return None
    name='trial_%d_s%d_%s.csv'%(n,stamp,hashlib.sha256(txt.encode()).hexdigest()[:10])
    (OUT/name).write_bytes(txt.encode())
    row=dict(n=n,rank=rank,dL=str(margin),gain=str(margin/D(n).sqrt()),old=orig_blocks,new=s,path=name,src=SOURCE.name)
    return row
def select(frame,count):
    lag={r['n'] for r in json.loads((P/'scratch_astra/gen_2/coord/baseline.json').read_text())['donors']}
    # Prior frontier tests and known focused geometry pilots, excluding broad descriptive analysis.
    touched={449,491,499,500,530,587,602,605,677,706,730,758,785,786,804,808,810,842,853,861,877,919,920,937,962}
    touched|={int(x) for x in (OUT/'extra_skip.txt').read_text().split()} if (OUT/'extra_skip.txt').exists() else set()
    d={}
    ref=json.loads((P/'.public-merge-inputs/leader_ref.json').read_text())
    with (P/'scratch_astra/gen_1/phase_map/phase_map.csv').open(newline='') as f:
        for row in csv.DictReader(f):d[int(row['n'])]=row
    eligible=[]
    for n,t in frame.groupby('n'):
        n=int(n)
        if n<450 or n in (touched|lag) or n in [i*i for i in range(21,32)]:continue
        q=t[['x','y','angle']].to_numpy()
        p,L=soc.norm(q)
        rL=float(ref[str(n)])
        if L>rL+3.e-8:continue
        rd=d[n]
        c=soc.select(p,0,0,L,gap_cut=.001)
        minx,maxx=np.min(p[:,0]),np.max(p[:,0])
        w=sum(np.isin(c[7],[0,1]))
        h=sum(np.isin(c[7],[2,3]))
        phase=rd['phase']
        tilt=float(1-int(rd['n_orth'])/n)
        slack=(L*L-n)/math.sqrt(n)
        near=(abs(L-rL)/math.sqrt(n))
        ae=float(rd['extent_x']);be=float(rd['extent_y'])
        exposure=(slack*1.0+.6*tilt+.4*min(1.,abs(ae-be)*5)+.4*(1-min(1.,len(c[0])/(5*n))))
        eligible.append((n,L,phase,tilt,slack,near,exposure,w,h,len(c[0]),rL))
    # Stratify by family and scale; rank geometric exposure within cells, not initial LP prediction.
    by={}
    for e in eligible:
        key=(e[2],(e[0]-450)//150)
        by.setdefault(key,[]).append(e)
    for v in by.values():v.sort(key=lambda e:(e[6],e[5],e[0]),reverse=True)
    groups=[]
    for k in range(max(map(len,by.values()))):
        block=sorted((vs[k] for vs in by.values() if k<len(vs)),key=lambda e:e[6],reverse=True)
        groups.extend(block)
        if len(groups)>=count:break
    return groups[:count],len(eligible)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--part',type=int,required=True)
    ap.add_argument('--count',type=int,default=80)
    ap.add_argument('--budget',type=float,default=84)
    a=ap.parse_args();part=a.part
    t0=time.monotonic()
    b=SOURCE.read_bytes()
    sh=hashlib.sha256(b).hexdigest()
    assert sh==json.loads(SOURCE.with_suffix('.json').read_bytes())['sha256']
    df=pd.read_csv(SOURCE)
    groups,total=select(df,a.count)
    groups=[e for e in groups if e[0] in (737,929,916,791)]
    if part==12:
        (OUT/'selection_refine.json').write_text(json.dumps(dict(src=SOURCE.name,sha256=sh,eligible=total,columns='n L phase tilt slack normalized_ref_gap geometry_exposure x_wall y_wall pair_corner_rows refL'.split(),groups=groups),indent=2,default=int))
    print('STUDY',part,SOURCE.name,total,len(groups),flush=True)
    own=[e for i,e in enumerate(groups) if i%2==part%2]
    ns=[x[0] for x in own]
    ps={int(i):t[['x','y','angle']].to_numpy() for i,t in df[df.n.isin(ns)].groupby('n')}
    blocks=split(b.decode('utf8'))
    ranks=[];fails=0
    for n,*_ in own:
        p,L=soc.norm(ps[n]);r=.00033
        t=time.monotonic();x=run_lp(p,L,r)
        if x is None:
            r=.00016;x=run_lp(p,L,r)
        if x is None:
            append(f'screen{part}.jsonl',dict(n=n,L=L,elapsed=time.monotonic()-t,status='unsolved'));fails+=1;continue
        delta,pred,d,method,ncon=x
        ranks.append((max(pred,0.4*delta)/math.sqrt(n),n,r,x));append(f'screen{part}.jsonl',dict(n=n,L=L,r=r,delta=delta,pred=pred,method=method,ncon=ncon,elapsed=time.monotonic()-t,status='ok'))
    ranks.sort(reverse=True);print('SCREEN',part,len(own),fails,time.monotonic()-t0,[(r,n,x[0],x[1]) for r,n,_,x in ranks[:12]],flush=True)
    for rank,n,r,x in ranks:
        if time.monotonic()-t0>a.budget or rank<2e-11:break
        t=time.monotonic()
        original=blocks[n-1]
        old=[judge((n,s))[1] for s in (original,transport(original))]
        if not all(old):continue
        p,L=soc.norm(ps[n]);L0=L
        trace=[];last=L
        for it in range(10):
            p,L,z=step(p,L,r,lp=x if it==0 else None); trace.append(z)
            if z['accepted']:
                r=min(.007,r*(2.2 if z['rate']>.8 else .90))
                if last-L>1e-9 and (it==0 or it==4 or it==8):
                    row=certify(n,p,old,rank,it)
                    if row:append(f'wins{part}.jsonl',row);print('WIN',row,flush=True);last=L
                if z['gain']<3e-11:break
            else:r*=.2
            if r<2.e-7 or time.monotonic()-t>15:break
        if last-L>1e-9:
            row=certify(n,p,old,rank,99)
            if row:append(f'wins{part}.jsonl',row);print('WIN',row,flush=True)
        append(f'restore{part}.jsonl',dict(n=n,L0=L0,L=L,trace=trace,elapsed=time.monotonic()-t))
        print('RESTORE',n,L0-L,time.monotonic()-t,flush=True)
    print('DONE',part,time.monotonic()-t0,flush=True)
if __name__=='__main__':main()


