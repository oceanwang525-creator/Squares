import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
s=open(r'scratch_astra\attack_b\pilot_lane_repack.py').read()
exec(s[:s.index('t0=')].replace('NN=[303,804]','NN=[585,636,804]'))

ss=s[s.index('def refill'):s.index('def run(')]
ss=ss.replace('def refill(p,L,ids,th,E=.02):','def augment(p,L,ids,th,E=.02):').split(' if len(out[-1])<len(ids)')[0]+'''
 if len(out[-1]) <= len(ids):return None
 pts=np.array(out[-1])@T.T+L/2
 if len(pts)>len(ids)+1:
  d=cKDTree(p[ids,:2]).query(pts)[0]
  pts=pts[np.argsort(d)[:len(ids)+1]]
 return np.column_stack((pts,np.full(len(pts),th)))
'''
exec(ss)
from scipy.spatial import cKDTree
t0=time.monotonic()
n=804;p=db[n];L0=extent(p);L=L0-.002;p=center(p,L)
arm=(p[:,1]>9.95).astype(int)
A=np.flatnonzero((p[:,0]<8.5)&(p[:,1]>9.95));B=np.flatnonzero((p[:,0]>7.5)&(p[:,1]<=9.95))
nodes=(B,A)
tilt=np.flatnonzero(abs(p[:,2])>.08)
ortho=np.flatnonzero(abs(p[:,2])<.035)
angles=np.array([np.median(p[np.intersect1d(g,tilt),2]) for g in nodes])
ts=cKDTree(p[tilt,:2]); aa=cKDTree(p[ortho,:2])
owner,other,*__,gap,_=contacts(p); h=np.minimum(gap.min(1),0)
near_t,nt=ts.query(p[:,:2]); near_o,no=aa.query(p[:,:2])
print('old arm counts',[(len(g),len(np.intersect1d(g,tilt))) for g in nodes],'angle',angles)
rng=np.random.default_rng(8048)
bestets=[]; D={}
for r in (0,1):
 pidx=nodes[r].copy();rng.shuffle(pidx)
 pidx=pidx[(near_t[pidx]<1.65)&(near_o[pidx]<1.65)]
 local=cKDTree(p[nodes[r],:2])
 dist,ids0=local.query(p[pidx[:73],:2],k=12)
 for k in (1,2,3,5,8,12):
  seen=set()
  for inds in ids0:
   ids=nodes[r][inds[:k]]
   key=tuple(sorted(ids))
   if key in seen:continue
   seen.add(key)
   ths=(0., angles[r],p[tilt[nt[ids[0]]],2])
   for z,th in enumerate(ths):
    if z==2 and abs(th-ths[1])<.01:continue
    for e in (.009,.024,.047,.086,.132):
     rec=D.setdefault((r,k,z),[0,0,1.,[]])
     rec[0]+=1
     q=augment(p,L,ids,th,e)
     if q is not None:
      rec[1]+=1
      rec[2]=min(rec[2],e)
      m=np.ones(len(p),bool);m[ids]=False
      tmp=np.vstack((p[m],q))
      raw=np.minimum(contacts(tmp)[4].min(1),0)
      c=float((raw**2).sum()+.014*abs(extent(tmp)-L0))
      rec[3].append((c,ids,q,e))
      break
print('recipients',sum(x[0] for x in D.values()),sum(x[1] for x in D.values()),'lowest E',[(k,round(v[2],3),v[1]) for k,v in D.items() if v[1]],'t',time.monotonic()-t0)
for r in (0,1):
 donors=np.intersect1d(nodes[1-r],tilt)
 jb=np.bincount(np.r_[owner[gap.min(1)<.001],other[gap.min(1)<.001]],minlength=len(p))
 pp=p[donors]
 hr=(np.abs(np.sin(pp[:,2]))+np.abs(np.cos(pp[:,2])))*.5
 g=np.min(np.column_stack((pp[:,:2]-hr[:,None],L-pp[:,:2]-hr[:,None])),1)
 # High pressure interface, outer wall contact, bulk bridge, and arm tip act as four different donor roles.
 donors=np.unique(np.r_[donors[np.argsort(g)[:6]],donors[np.argsort(near_o[donors])[:6]],donors[np.argsort(-jb[donors])[:6]],donors[np.argsort(np.sum(pp[:,:2],axis=1))[-6:]]])
 for k,v in D.items():
  if k[0]!=r:continue
  for c,ids,q,e in sorted(v[3],key=lambda x:x[0])[:2]:
   bestets.append((r,k,c,ids,q,e,donors.copy()))
print('diverse recipient candidates',len(bestets),'t',time.monotonic()-t0)
if not bestets:sys.exit()
# A/B control is identical surgery but donor removed from the same arm, not from the opposite arm.
import family_polish as fp
linprog=fp.linprog
def single(*args,**kwargs):
 kwargs.setdefault('options',{})['threads']=1
 return linprog(*args,**kwargs)
fp.linprog=single
top=[]
for r in (0,1):
 for a in sorted([x for x in bestets if x[0]==r],key=lambda x:x[2])[:2]:
  _,k,c,ids,q,e,donors=a
  cnt=0
  for mode in (0,1):
   d0=donors if mode else np.intersect1d(nodes[r],tilt)
   d0=d0[~np.isin(d0,ids)]
   z=np.linalg.norm(p[d0,:2]-p[ids,:2].mean(0),axis=1)
   d0=d0[z>2.8]
   for d in d0[np.argsort(-jb[d0])[:2]]:
    if time.monotonic()-t0>34:break
    mask=np.ones(n,bool);mask[np.r_[ids,d]]=False
    x=np.vstack((p[mask],q))
    v=_alm_prepolish(x,L,outer_iters=9,inner_iters=105)
    if v is None:continue
    g,v=inflate(v)
    top.append((g,mode,r,k,ids,d,v))
    print('ALM',r,mode,k,'donor',int(d),'eps',e,'side',round(g,12),'elapsed',round(time.monotonic()-t0,2))
for mode in (0,1):
 tr=sorted((x for x in top if x[1]==mode),key=lambda x:x[0])
 if not tr:continue
 g,mode,r,k,ids,d,v=tr[0]
 if time.monotonic()-t0<36:
  j,w=fp.free_slp_polish(v,iters=5,trust0=.005)
  h,w=inflate(w)
  if h<g:g,v=h,w
 print('DUAL','cross' if mode else 'same',r,k,len(ids),int(d),g,cert(v),'elapsed',round(time.monotonic()-t0,2))
 if g<L0-1e-9:print('WIN',cert(v),repr(v.tolist()))

