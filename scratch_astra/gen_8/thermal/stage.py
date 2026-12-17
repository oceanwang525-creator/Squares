import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
import difflib, hashlib, json, shutil
from pathlib import Path
base=Path(ROOT)/'.public-merge-inputs'
here=Path(__file__).resolve().parent
out=here/'staged'
out.mkdir(exist_ok=True)
def one(s,old,new):
    assert s.count(old)==1,repr(old)
    return s.replace(old,new)
def build(name,s):
    if name=='gpu_engine.py':
        start=s.index('class ThermalGuard:')
        end=s.index('def normalize_pose',start)
        s=s[:start]+'from thermal_guard import ThermalGuard, gpu_guard\n\n\n'+s[end:]
        s=one(s,'self.guard = ThermalGuard()','self.guard = gpu_guard')
    if name=='family_gpu.py':
        s=one(s,'from gpu_engine import ThermalGuard, normalize_pose','from gpu_engine import ThermalGuard, normalize_pose\nfrom thermal_guard import gpu_guard')
        s=one(s,'self.thermal = ThermalGuard()','self.thermal = gpu_guard\n        self.thermal.check()')
    if name=='gpu_runtime.py':
        s=one(s,"import numpy as np","import numpy as np\nfrom thermal_guard import gpu_guard")
        s=one(s,'    check(drv.cuMemAlloc_v2','    gpu_guard.check(array.nbytes)\n    check(drv.cuMemAlloc_v2')
        s=one(s,'check(drv.cuInit(0))','gpu_guard.check(512 * 1024 * 1024)  # context headroom\ncheck(drv.cuInit(0))')
    s=one(s,'    check(drv.cuLaunchKernel','    gpu_guard.check()\n    check(drv.cuLaunchKernel')
    return s
def main():
    patches=[]
    manifest={}
    for name in ('gpu_engine.py','gpu_runtime.py','family_gpu.py','thermal_guard.py'):
        path=base/name
        raw=path.read_bytes() if path.exists() else b''
        old=raw.decode('utf8').replace('\r\n','\n')
        if name=='thermal_guard.py':
            assert not raw, 'thermal_guard.py already exists; review'
            src=(here/name).read_text(encoding='utf8')
        else:
            src=build(name,old)
        compile(src,name,'exec')
        dst=out/name
        dst.write_bytes(src.replace('\n','\r\n' if b'\r\n' in raw else '\n').encode('utf8'))
        manifest[name]={'base':hashlib.sha256(raw).hexdigest() if raw else None,'staged':hashlib.sha256(dst.read_bytes()).hexdigest()}
        patches.extend(difflib.unified_diff(old.splitlines(True),src.splitlines(True),fromfile='a/.public-merge-inputs/'+name if raw else '/dev/null',tofile='b/.public-merge-inputs/'+name))
    (here/'guard.patch').write_bytes(''.join(patches).encode('utf8'))
    (here/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('STAGED AND COMPILED', list(manifest))
if __name__=='__main__':main()
