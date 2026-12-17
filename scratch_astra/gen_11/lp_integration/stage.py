import os, sys, json, hashlib, ast
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
P=Path(ROOT); data=P/'.public-merge-inputs'; d=P/'scratch_astra/gen_11/lp_integration'
d.mkdir(exist_ok=True)
def replace(s,a,b):
    if s.count(a)!=1:raise RuntimeError(f'Expected 1 anchor, found {s.count(a)}: {a[:80]!r}')
    return s.replace(a,b)
def load(f):return (data/f).read_text(encoding='utf8')
def write(f,s):
    ast.parse(s,filename=f)
    (d/f).write_text(s,encoding='utf8')
q=load('corner_soc.py')
q=replace(q,'def _certify(base, n, q):','def _certify(base, n, q, *, margin=None):')
q=replace(q,'    """Verify both modes against the *same* full-file baseline, no writes."""','''    """Verify both modes against the same full-file baseline, no writes."""
    decision_margin = MARGIN if margin is None else D(margin)
    if not decision_margin.is_finite() or decision_margin < 0:
        raise ValueError('invalid certification margin')''')
q=replace(q,'max(new[1:]) < old[1]-MARGIN','max(new[1:]) < old[1]-decision_margin')
q=replace(q,'new[0] < old[0]-MARGIN','new[0] < old[0]-decision_margin')
write('corner_soc.py',q)
q=load('long_ipm.py')
q=replace(q,'def polish_seed(job, *, stage4=None):','def polish_seed(job, *, stage4=None, stage4_v17=False):')
q=replace(q,"                s4=run_sparse_soc(q4,steps=10,cancelled=stop_flag.exists,budget=5.,engine='ipm')",'''                # Initial canary: same total budget as v16, capped radius for
                # certified near seeds; other callers and old operators retain
                # the validated v16 path unless the scheduler explicitly opts in.
                if stage4_v17:
                    finish=bool(abs(L4-L)<2.e-5)
                    s4=run_sparse_soc(q4,steps=32 if finish else 16,
                            cancelled=stop_flag.exists,budget=5.,engine='ipm',
                            initial_radius=.00035,max_rad=.0012,
                            gain_tol=1.e-13 if finish else None,
                            min_rad=1.e-8 if finish else None,finish=finish)
                else:
                    s4=run_sparse_soc(q4,steps=10,cancelled=stop_flag.exists,budget=5.,engine='ipm')''')
write('long_ipm.py',q)
print('staged corner_soc optional exact margin and long_ipm Stage-4 canary')


