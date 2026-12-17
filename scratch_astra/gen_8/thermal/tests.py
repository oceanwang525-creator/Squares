import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'staged'))
from thermal_guard import ThermalGuard,GuardStop
from unittest.mock import patch
def run(name, readings, *, fail=False, nbytes=0, stop=False):
    q=iter(readings)
    def read():
        x=next(q)
        if isinstance(x,Exception):raise x
        return x
    g=ThermalGuard(read=read,clock=lambda:1.,sleep=lambda _:None,stopping=lambda:stop)
    try:g.check(nbytes)
    except GuardStop as ex:
        assert fail and ex.code==(0 if stop else 2)
        try:g.check()
        except GuardStop:pass
        else:raise AssertionError('latch')
    else: assert not fail
    assert list(q)==[] or stop
    print('PASS '+name)
run('cold',[(42.,2400)])
run('cooling',[(69.,2500),(66.,2400),(64.,2450)])
run('soft memory',[(53.,7810),(54.,7490)])
run('predicted memory',[(53.,7700),(54.,7000)],nbytes=128*1024*1024)
run('hard temperature',[(72.,2450)],fail=True)
run('hard board memory',[(61.,8192)],fail=True)
run('sensor exception',[OSError('missing smi')],fail=True)
run('nonfinite temperature',[(float('nan'),2300)],fail=True)
run('malformed memory',[(40.,-1)],fail=True)
run('STOP',[],fail=True,stop=True)
run('cooldown exceeded',[(70.,2300)]*121,fail=True)
with patch('thermal_guard.subprocess.check_output',return_value=b'44.00, 2334\r\n'):
    assert ThermalGuard._smi()==(44.,2334.)
with patch('thermal_guard.subprocess.check_output',return_value=b'N/A, 2334\r\n'):
    try: ThermalGuard._smi()
    except ValueError:pass
    else:raise AssertionError('N/A')
print('PASS smi parser and unavailable sensor')
