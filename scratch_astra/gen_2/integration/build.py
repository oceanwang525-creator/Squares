import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'D:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs', ROOT, rf'{ROOT}\.cert-runtime', rf'{ROOT}\.optimization-deps']
from pathlib import Path
import hashlib, json
here=Path(ROOT)/'scratch_astra/gen_2/integration'
root=Path(ROOT)

import difflib
base=(root/'run.py').read_bytes()
expected='649823f7e4b5af75e73160a7c9d10fd5fcb3aaf38d3342aaef57984c34b6791f'
digest=lambda b:hashlib.sha256(b).hexdigest()
assert digest(base)==expected, 'run.py changed; regenerate and review manually'
assert not (root/'.public-merge-inputs/corner_soc.py').exists()
nl=b'\r\n' if b'\r\n' in base else b'\n'
def substitute(data,mark,insert):
    marker=mark.encode()+nl
    assert data.count(marker)==1, mark
    return data.replace(marker,marker+insert.replace('\n',nl.decode()).encode(),1)
patched=substitute(base,"ROOT=Path(__file__).resolve().parent","""if __name__=='__main__' and sys.argv[1:2]==['soc']:
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['SQUARES_WORKERS']='1'
""")
patched=substitute(patched,'def run(mode):',"""    if mode=='soc':
        from corner_soc import run_soc
        p=best()
        verified(p)
        return run_soc(p,best,sys.argv[2:])
""")
for name,content in [('run.py',patched),('run.py.orig',base)]:
    (here/name).write_bytes(content)
mod=(here/'corner_soc.py').read_bytes()
assert not mod.startswith(b'\xef\xbb\xbf')
patch=''
for path,old,new in [('run.py',base,patched),('.public-merge-inputs/corner_soc.py',b'',mod)]:
    compile(new,path,'exec')
    patch+=f'diff --git a/{path} b/{path}\n'
    if not old: patch+='new file mode 100644\n'
    patch+=''.join(difflib.unified_diff(old.decode().splitlines(True),new.decode().splitlines(True),fromfile='a/'+path if old else '/dev/null',tofile='b/'+path))
(here/'v14.patch').write_bytes(patch.encode())
manifest={'old_run':digest(base),'run.py':digest(patched),'corner_soc.py':digest(mod),'v14.patch':digest(patch.encode())}
(here/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
print(manifest)
