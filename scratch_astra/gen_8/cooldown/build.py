import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
H=Path(__file__).resolve().parent
R=Path(ROOT)
import difflib,hashlib
def sub(a,x,y):
    if a.count(x)!=1: raise ValueError((x,a.count(x)))
    return a.replace(x,y)
def put(src,txt,name):
    old=src.read_text(encoding='utf8')
    compile(txt,str(src),'exec')
    (H/(name+'.new')).write_text(txt,encoding='utf8',newline='\n')
    (H/(name+'.patch')).write_text(''.join(difflib.unified_diff(old.splitlines(True),txt.splitlines(True),fromfile=name,tofile=name+'.new')),encoding='utf8',newline='\n')
    print('source',src,hashlib.sha256(src.read_bytes()).hexdigest())
learner=R/'.public-merge-inputs/self_learner.py'
run=R/'run.py' if '--legacy' in sys.argv else H.parent/'stage_review/run.py.new'
l=learner.read_text(encoding='utf8')
methods="""
    # Ephemeral negative cache: (n,rounded D4) is a lookup key, not a basin ID.
    # Called under state_lock. Never pickle these arrays into .learner_state.
    def diff_cooldown(self, n, d4, q, delta, inf, ref):
        if delta>0 or not (math.isfinite(d4) and math.isfinite(delta) and math.isfinite(inf)):
            return False
        key=(int(n),round(float(d4),2))
        ep=self.state['episodes']
        for last,k,inc,old_delta,old_inf,old in reversed(self._failed_diff):
            if ep-last>=1024:break
            if k!=key or inc!=ref or delta>old_delta or inf<old_inf:continue
            if _same_failed_geometry(q,old):
                return True
        return False

    def note_failed_diff(self,n,d4,q,delta,inf,ref):
        if delta<=0 and math.isfinite(d4) and math.isfinite(inf) and np.isfinite(q).all():
            self._failed_diff.append((self.state['episodes'],(int(n),round(float(d4),2)),
                                      float(ref),float(delta),float(inf),q.copy()))

"""
geom="""
def _same_failed_geometry(a,b):
    # Bijective nearest matches, up to rotations, reflection and renumbering.
    # D4 distance alone ignores angles, and many unrelated poses share the max.
    if a.shape!=b.shape or not len(a) or not np.isfinite(a).all():return False
    p=a[:,:2]-a[:,:2].mean(0)
    tree=cKDTree(b[:,:2]-b[:,:2].mean(0))
    for swap in (0,1):
        for sx in (1,-1):
            for sy in (1,-1):
                pts=(p[:,::-1] if swap else p)*(sx,sy)
                d,i=tree.query(pts,k=1,distance_upper_bound=.0005)
                if not np.isfinite(d).all() or np.unique(i).size!=len(i):continue
                det=(-1 if swap else 1)*sx*sy
                da=(a[:,2]*det-b[i,2]+math.pi/4.)%(math.pi/2.)-math.pi/4.
                if np.max(np.abs(da))<.0005:return True
    return False

"""
l=sub(l,'class SelfLearner:',geom+'class SelfLearner:'+methods)
l=sub(l,'        self.root = root','        self._failed_diff=deque(maxlen=64)\n        self.root = root')
put(learner,l,'self_learner.py')
r=run.read_text(encoding='utf8')
r=sub(r,'# future -> (n, op, reg, params, r64)','# future -> (n, op, reg, params, bucket, diff_ticket)')
r=sub(r,'bucket_key,trust=0.014):','bucket_key,trust=0.014,diff_ticket=None):')
r=sub(r,'inflight[fut]=(n_val,op,reg,params,bucket_key)','inflight[fut]=(n_val,op,reg,params,bucket_key,diff_ticket)')
r=sub(r,'for f,(n_val,op,reg,params,bucket_key) in done_items:','for f,(n_val,op,reg,params,bucket_key,diff_ticket) in done_items:')
r=sub(r,'                real_gain=0.0\n                if arr is not None:',"""                real_gain=0.0
                # Cache only genuine, completed, no-improvement attempts. Never
                # cache a skipped submit, a stale result, exception, STOP or win.
                if (diff_ticket is not None and bucket_key=='diff_topo'
                        and arr is None and gain==0 and n_res==n_val
                        and diff_ticket[-1]==Ls[n_res] and not (ROOT/'STOP.txt').exists()):
                    learner.note_failed_diff(n_res,*diff_ticket)
                if arr is not None:""")
r=sub(r,'                        if ok_c:\n                            if bk_c==',"""                        if ok_c:
                            ticket=None
                            if bk_c==""")
r=sub(r,'                                n_dtop+=1',"""                                if learner.diff_cooldown(n,dist_c,q_cand,dL_c,inf_c,Ls[n]):
                                    print(f'diff cooldown ep={learner.state["episodes"]+1} n={n} d4={dist_c:.5f}',flush=True)
                                    continue
                                ticket=(dist_c,q_cand.copy(),dL_c,inf_c,Ls[n])
                                n_dtop+=1""")
r=sub(r,'dist_c,gap_c,bk_c))','dist_c,gap_c,bk_c,ticket))')
r=sub(r,'dist_c,gap_c,bk_c in passing_cands:','dist_c,gap_c,bk_c,ticket in passing_cands:')
r=sub(r,'bk_c,trust=t_lp)','bk_c,trust=t_lp,diff_ticket=ticket)')
put(run,r,'run.py')
