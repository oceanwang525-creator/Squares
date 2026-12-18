"""Prepare the isolated board. Import only raw numeric witnesses, then dual-certify."""
from pathlib import Path
import sys, io, subprocess, re
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT)]
import run
import hyper_desktop_engine
import numpy as np
from cert_publish import CertifiedBookManager

REV = '7fe8988f31038bf7033a5f13554a2cc7bbdbede0'

def load_github_arrays():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT)
    files = git('ls-tree', '-r', '--name-only', REV, 'scratch_opus').decode().splitlines()
    for name in files:
        m = re.fullmatch(r'scratch_opus/(?:b1_full/gain_n|deep_runs/win_bind_n)(\d+)_.*\.npy', name)
        if m:
            q = np.load(io.BytesIO(git('show', REV + ':' + name)), allow_pickle=False)
            yield int(m[1]), q, 'v22_' + Path(name).stem

if __name__ == '__main__':
    bm = CertifiedBookManager()
    run.verified(bm.path)
    print('Found GitHub witnesses', flush=True)
    cands = list(load_github_arrays())
    print([(n,q.shape,tag) for n,q,tag in cands],flush=True)
    print(bm.try_certify_and_publish(cands, gen_tag='github_7fe8988', cascade_lshell=False))
    run.verified(bm.path)
