import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import hashlib,json,difflib
root=Path(ROOT);here=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
run=(root/'run.py').read_bytes()
old=(root/'.public-merge-inputs/corner_soc.py').read_bytes()
assert sha(run)=='f33f7202b9e380db1e65a489a551d3cdb5f199cd61e87addd3af1467b398391a', 'run.py changed'
assert sha(old)=='e4b553cf045da2822ec4fc90541360d96e035071cb874cde9b91d3a1fee5eaeb', 'corner_soc.py changed'
assert not (root/'.public-merge-inputs/corner_soc_sparse.py').exists(), 'target sibling already exists'
text=old.decode()
def replace(before,after):
    global text
    assert text.count(before)==1,before
    text=text.replace(before,after,1)
replace("def _emit(folder, n, raw):","def _emit(folder, n, raw, algorithm='soc14'):")
replace("    out = folder / f'eligible-cycle-astra-soc14-{tag}-{n}.csv'","    out = folder / f'eligible-cycle-astra-{algorithm}-{tag}-{n}.csv'")
replace("    parser.add_argument('--steps', type=int, default=12, choices=range(1, 49))","""    parser.add_argument('--steps', type=int, choices=range(1, 49))
    parser.add_argument('--solver', choices=('ds','ipm'), default='ds',
                        help='v14 default DS or v15 opt-in guarded sparse IPM (no GPU)')
    parser.add_argument('--budget', type=float, default=None,
                        help='per-group LP search seconds for --solver ipm only (default 18; excludes official cert)')""")
replace("    opts = parser.parse_args(args)","""    opts = parser.parse_args(args)
    if opts.budget is not None and (opts.solver != 'ipm' or not 0.1 <= opts.budget <= 180.):
        parser.error('--budget requires --solver ipm and 0.1..180 seconds')
    steps = opts.steps if opts.steps is not None else (8 if opts.solver=='ipm' else 12)
    if opts.solver=='ipm':
        from corner_soc_sparse import run_sparse_soc""")
replace("    print('v14 corner SOC:', path.name, 'publish=' + str(opts.publish), flush=True)","""    label = 'v15 sparse IPM corner SOC:' if opts.solver=='ipm' else 'v14 corner SOC:'
    print(label, path.name, 'publish=' + str(opts.publish), flush=True)""")
replace("        q = corner_soc(q, opts.steps, halted)","""        metrics={}
        if opts.solver=='ipm':
            q=run_sparse_soc(q,steps=steps,cancelled=halted,budget=18. if opts.budget is None else opts.budget,trace=metrics)
        else:
            q=corner_soc(q,steps,halted)
        if metrics:
            print('sparse IPM search',n,json.dumps(metrics),flush=True)""")
replace("            report['queued'] = _emit(root / '.public-merge-inputs', n, raw).name","""            algo='soc15ipm' if opts.solver=='ipm' else 'soc14'
            report['queued'] = _emit(root / '.public-merge-inputs', n, raw, algo).name""")
new=text.encode()
sparse=(here/'corner_soc_sparse.py').read_bytes()
paths=[('.public-merge-inputs/corner_soc.py',old,new),('.public-merge-inputs/corner_soc_sparse.py',b'',sparse)]
patch=''
for f,pre,post in paths:
    compile(post,f,'exec')
    patch+=f'diff --git a/{f} b/{f}\n'
    if not pre:patch+='new file mode 100644\n'
    patch+=''.join(difflib.unified_diff(pre.decode().splitlines(True),post.decode().splitlines(True),fromfile='a/'+f if pre else '/dev/null',tofile='b/'+f))
(here/'corner_soc.py').write_bytes(new)
(here/'corner_soc.py.orig').write_bytes(old)
(here/'v15.patch').write_bytes(patch.encode())
(here/'manifest.json').write_text(json.dumps({'run.py':sha(run),'old_corner_soc':sha(old),'corner_soc.py':sha(new),'corner_soc_sparse.py':sha(sparse),'v15.patch':sha(patch.encode())},indent=2)+'\n',encoding='utf8')
print((here/'manifest.json').read_text())
