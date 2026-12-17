import os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
s=open(r'scratch_astra\attack_b\pilot_lane_repack.py').read()
exec(s[:s.index('t0=')].replace('NN=[303,804]','NN=[585,636,804]'))
import family_polish as fp
linprog=fp.linprog
def single(*args,**kwargs):
 kwargs.setdefault('options',{})['threads']=1
 return linprog(*args,**kwargs)
fp.linprog=single

exec(s[s.index('def refill'):s.index('def run(')])
start=time.monotonic()
for n in (585,804,636):
 L0=extent(db[n]);L=L0-.001
 p=center(db[n],L)
 tilt=np.flatnonzero(abs(p[:,2])>.08);aa=np.flatnonzero(abs(p[:,2])<.035)
 T=cKDTree(p[tilt,:2]);A=cKDTree(p[aa,:2]); rng=np.random.default_rng(n)
 groups={}; num=0
 for mode in (0,1):
  src,dst,ts,td=(tilt,aa,T,A) if not mode else (aa,tilt,A,T)
  near,j=td.query(p[src,:2])
  I=np.flatnonzero(near<1.35);rng.shuffle(I)
  for k in (1,):
   seen=set()
   for m in I[:55]:
    _,jj=ts.query(p[src[m],:2],k)
    ids=src[np.atleast_1d(jj)]
    key=tuple(sorted(ids))
    if key in seen:continue
    seen.add(key)
    th=p[dst[j[m]],2] if mode else 0
    for e in (.013,.043,.095,.16):
     num+=1
     cnt,q=refill(p,L,ids,th,e)
     if q is not None:
      h=np.minimum(contacts(q)[4].min(1),0)
      v=float(np.linalg.norm(h)**2+(extent(q)-L0)**2)
      groups.setdefault((mode,k),[]).append((v,p[ids,:2].mean(0),ids,q[ids],e))
      break
 candidates=[]
 for (mode,k),gg in groups.items():
  if mode:continue
  for u,x,a,t,e in gg:
   for v,y,b,z,f in groups.get((1,k),[]):
    if np.linalg.norm(x-y)<4:continue
    arm=(x[1]-L*.34)*(y[1]-L*.34)<0
    candidates.append((u+v,k,arm,a,b,t,z,e,f))
 print(n,'fit tests',num,'groups',{k:len(v) for k,v in groups.items()},'pairs',len(candidates),round(time.monotonic()-start,2))
 best=(float('inf'),None)
 used=set()
 for val,k,arm,a,b,t,z,e,f in sorted(candidates,key=lambda x:x[0]*(1 if x[2] else 3)):
  if (k,arm) in used:continue
  used.add((k,arm))
  if len(used)>7:break
  q=p.copy();q[a]=t;q[b]=z
  v=_alm_prepolish(q,L,outer_iters=14,inner_iters=210)
  if v is None:continue
  m,v=inflate(v)
  if m>L0+.2:
   print('reject',n,k,arm,m)
   continue
  ll,qq=fp.free_slp_polish(v,iters=22,trust0=.004)
  g,qq=inflate(qq)
  print('pilot',n,k,arm,'eps',e,f,'alm',round(m,9),'slp',round(g,11),'time',round(time.monotonic()-start,2))
  if g<best[0]:best=g,qq
  if g<L0-1e-9:
   print('candidate',cert(qq),repr(qq.tolist()))
 if best[1] is not None:print('DUAL',n,L0,best[0],cert(best[1]),'elapsed',time.monotonic()-start)
 if time.monotonic()-start>73:break

