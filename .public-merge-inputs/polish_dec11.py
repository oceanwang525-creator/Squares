import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from merge_contact_opt import *
from concurrent.futures import ProcessPoolExecutor

def polish(job):
    n,p=job
    p=p.copy()
    p[:,:2]-=p[:,:2].mean(0)
    initial=extent(p)
    for trust in (.025,.012,.004,.001):
        q=step(p,trust,repair=True)
        if extent(q)>=extent(p)-1e-9:break
        p=q
    if extent(p)<initial-1e-8:return n,p
    return n,None
def main():
    df=pd.read_csv(ROOT/'merged-public-20261211.csv')
    jobs=[]
    for n,g in df.groupby('n'):
        p=g[['x','y','angle']].to_numpy()
        if n>4 and np.any(abs(np.sin(2*p[:,2]))>1e-5):jobs.append((int(n),p))
    with ProcessPoolExecutor(max_workers=4) as pool,(ROOT/'.public-merge-inputs/polish-dec11.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','n','square_id','x','y','angle'])
        for i,(n,p) in enumerate(pool.map(polish,jobs,chunksize=1)):
            if p is not None:
                w.writerows([n*(n-1)//2+k,n,k,*row] for k,row in enumerate(p.tolist()));f.flush();print('candidate',n,flush=True)
            if i%100==0:print('screened',i+1,'/',len(jobs),flush=True)
