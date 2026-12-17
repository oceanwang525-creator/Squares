import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import numpy as np
import csv, json, math, time, argparse
from fractions import Fraction
from collections import Counter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

BASE=Path(ROOT)/"optimized-22.065097071689993.csv"
OUT=Path(ROOT)/"scratch_astra"/"gen_1"/"phase_map"
EPS=.035

def morphology(p,L):
    a=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    o=np.abs(a)<EPS
    n=len(p)
    minband=min(int(np.sum(a>=EPS)),int(np.sum(a<=-EPS)))
    maxband=n-int(o.sum())-minband
    t=len(a)-int(o.sum())
    nAA=int(o.sum())
    phase='orth' if t<3 else 'balanced-dual' if minband>=max(5,.32*t) else 'weak-dual' if minband>=max(3,.1*t) else 'single'
    I=np.flatnonzero(~o)
    u=a[I]; q=p[I,:2]
    graph=[]; details=[]
    for radius in (1.15,1.23):
        i,j=cKDTree(q).query_pairs(radius,output_type='ndarray').T
        keep=(np.sign(u[i])==np.sign(u[j]))&(np.abs(u[i]-u[j])<=.16)
        i=i[keep];j=j[keep]
        if t:
            nn,c=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(t,t)),directed=False)
            sz=np.bincount(c)
            graph.append([int(sz[k]) for k in sorted(np.where(sz>=5)[0],key=lambda k:-sz[k])])
            if radius>1.2:
                for k in sorted(np.where(sz>=5)[0],key=lambda k:-sz[k]):
                    pts=q[c==k];ang=float(np.median(u[c==k])); mu=pts.mean(0); xx=pts-mu
                    cr=(np.abs(np.cos(u[c==k]))+np.abs(np.sin(u[c==k])))*.5
                    span=(pts+cr[:,None]).max(0)-(pts-cr[:,None]).min(0)
                    es=np.linalg.eigvalsh(xx.T@xx/len(pts))
                    details.append([int(sz[k]),round(math.degrees(ang),4),*(np.round(mu/L,5).tolist()),*(np.round(span,5).tolist()),round(float(np.sqrt(es[1]/max(es[0],1.e-8))),3)])
        else:graph.append([])
    if t:
        absd=np.degrees(abs(u))
        hist=np.bincount(np.rint(absd).astype(int),minlength=46)
        om=int(hist.argmax())
        band=absd[abs(absd-om)<=1.5]
        theta=float(np.median(band))
        frac=Fraction(math.tan(math.radians(theta))).limit_denominator(13)
        rat=f'{frac.numerator}/{frac.denominator}'
        err=theta-math.degrees(math.atan(float(frac)))
        p10,p50,p90=np.quantile(absd,[.1,.5,.9])
    else: theta=err=p10=p50=p90=0.;rat='0/1';band=[]
    return dict(n_orth=nAA,n_major=maxband,n_minor=minband,phase=phase,mode_deg=theta,modal_fraction=len(band)/max(t,1),q10_deg=p10,median_deg=p50,q90_deg=p90,rational_hint=rat,rational_err_deg=err,comp_115=';'.join(map(str,graph[0])),comp_123=';'.join(map(str,graph[1])),comp_detail=json.dumps(details,separators=(',',':')))

def scan(path):
    ref=json.loads((Path(ROOT)/".public-merge-inputs"/"leader_ref.json").read_text(encoding="utf-8"))
    raw=np.loadtxt(path,delimiter=",",skiprows=1,usecols=(0,1,2,3,4,5),ndmin=2)
    nn=np.arange(1,1001)
    assert len(raw)==500500 and np.array_equal(raw[:,1],np.repeat(nn,nn))
    assert np.array_equal(raw[:,0],np.arange(500500))
    rows=[]
    for n in range(1,1001):
        off=n*(n-1)//2
        a=raw[off:off+n,3:]
        assert np.array_equal(raw[off:off+n,2],np.arange(n))
        m=math.isqrt(n);S=n-m*m
        r=(np.abs(np.sin(a[:,2]))+np.abs(np.cos(a[:,2])))*.5
        lo=(a[:,:2]-r[:,None]).min(0);hi=(a[:,:2]+r[:,None]).max(0)
        w,h=hi-lo;L=max(w,h); refL=float(ref[str(n)])
        p=a.copy();p[:,:2]-=lo
        d=dict(n=n,m=m,S=S,fill=S/(2*m+1),L=float(L),extent_x=w,extent_y=h,L_minus_m=L-m,L_minus_sqrtn=L-math.sqrt(n),score=L/math.sqrt(n)-1,refL=refL,ref_minus_m=refL-m,gap=(L-refL)/math.sqrt(n),packing_void=L*L-n)
        d.update(morphology(p,L));rows.append(d)
    by={(r['m'],r['S']):r for r in rows}
    for a in rows:
        p=by.get((a['m']-1,a['S']))
        a['donor_n_prev_sameS']=p['n'] if p else 0
        a['dL_minus_m_prev_sameS']=a['L_minus_m']-p['L_minus_m'] if p else None
        a['dMode_prev_sameS']=a['mode_deg']-p['mode_deg'] if p else None
        a['phase_flip_prev_sameS']=int(a['phase']!=p['phase']) if p else None
    return rows

def metrics(rows, fit, mode):
    actual=np.array([a['mode_deg'] for a in rows])
    pred=[]; top=[]
    for a in rows:
        if mode[0]=='boundary':
            near=sorted(fit,key=lambda p:abs(a['fill']-p['fill']))[:mode[1]]
            d=lambda p:abs(a['fill']-p['fill'])+.025
        elif mode[0]=='S':
            pool=[p for p in fit if p['S']==a['S']]
            near=sorted((pool or fit),key=lambda p:abs(a['m']-p['m']) if pool else abs(a['fill']-p['fill'])+.005*abs(a['m']-p['m']))[:mode[1]]
            d=lambda p:1.+abs(a['m']-p['m'])+2*abs(a['S']-p['S'])
        else:
            _,nr,weight,period=mode
            def d(p):
                dm=abs(p['m']-a['m'])
                return .4+weight*abs(p['S']-a['S'])/(1+.2*a['S'])+15*abs(p['fill']-a['fill'])+.19*dm+(.42 if period>1 and dm%period!=0 else 0.)
            near=sorted(fit,key=d)[:nr]
        rank=Counter()
        for p in near:rank[p['phase']]+=1/d(p)**2
        cls=rank.most_common(1)[0][0]; top.append(cls)
        f=[r for r in near if r['phase']==cls] or near
        pred.append((sum(r['mode_deg']/d(r)**2 for r in f)/sum(1/d(r)**2 for r in f),sum(r['L_minus_m']/d(r)**2 for r in f)/sum(1/d(r)**2 for r in f)))
    cls=[a['phase'] for a in rows]
    acc=float(np.mean(np.equal(top,cls)))
    macro=float(np.mean([np.mean([p==q for p,q in zip(top,cls) if q==k]) for k in set(cls)]))
    flags=np.array([a['phase']!='orth' for a in rows])
    aa,rr=np.asarray(pred).T
    an=float(np.mean(abs(aa[flags]-actual[flags])))
    rl=float(np.mean(abs(rr-np.array([a['L_minus_m'] for a in rows]))))
    return dict(accuracy=acc,balanced_accuracy=macro,tilt_angle_MAE_deg=an,residual_MAE=rl,tilt_only_phase_accuracy=float(np.mean(np.equal(top,cls)[flags])),N=len(rows)),list(zip(top,aa,rr))

def validate(rows):
    # Fixed splits by whole m-shells. m=31 is truncated at n=1000, unchanged.
    dev=[x for x in rows if x['m']<=24]
    val=[x for x in dev if 17<=x['m']]
    train=[x for x in dev if x['m']<17]
    test=[x for x in rows if x['m']>=25]
    assert not any(x['m']>=25 for x in dev)
    configs=[('joint',k,w,e) for k in (3,7,15) for w in (.3,1.,3.) for e in (1,2,3)]
    def objective(spec):
        m,_=metrics(val,train,spec)
        return (m['balanced_accuracy']+.3*m['tilt_only_phase_accuracy']-.15*m['tilt_angle_MAE_deg']/10-.1*m['residual_MAE'])
    spec=max(configs,key=objective)
    result={}
    for name,k in [('fill baseline',('boundary',7)),('same-S baseline',('S',1)),('joint model',spec)]:
        val_stats=metrics(val,train,k)[0]
        res,detail=metrics(test,dev,k)
        result[name]=dict(config=k,validation=val_stats,holdout=res)
        if name=='joint model':
            for a,(cl,aa,rr) in zip(test,detail):a['predict_phase'],a['predict_mode_deg'],a['predict_L_minus_m']=cl,aa,rr
    return result


def svg(rows):
    from html import escape
    W,H=1150,895
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">','<rect x="0" y="0" width="100%" height="100%" fill="#faf9f5"/>','<g font-family="sans-serif" fill="#23272a">','<text x="55" y="38" font-size="25" font-weight="700">Squares phase map (n=1..1000)</text>','<text x="55" y="60" font-size="13">Snapshot: optimized-22.065097071689993.csv | n=m²+S | Rows m, columns S; hover for lengths.</text>']
    colors={'orth':'#959ba5','single':'#186877','weak-dual':'#d48526','balanced-dual':'#7862ad'}
    rgb=lambda a,b,t:'#'+''.join(f'{round(x+(y-x)*t):02x}' for x,y in zip(a,b))
    def gapcolor(g):
        if g>0:return rgb((245,237,224),(167,45,38),min(1,g/.000425)**.66)
        return rgb((245,245,243),(19,110,99),min(1,max(0,-g/.000425))**.66)
    def panel(title,y,f):
        out.append(f'<text x="55" y="{y-18}" font-size="19" font-weight="700">{escape(title)}</text>')
        for m in (1,5,10,15,20,25,30):
            out.append(f'<text x="47" y="{y+(m-1)*10+8}" text-anchor="end" font-size="10">m={m}</text>')
        for S in range(0,63,5):
            out.append(f'<text x="{55+S*16}" y="{y+326}" font-size="10">S={S}</text>')
        for r in rows:
            x=55+r['S']*16; yy=y+(r['m']-1)*10
            c=f(r)
            tt=f"n={r['n']}, m={r['m']}, S={r['S']} | {r['phase']}, mode {r['mode_deg']:.3f}deg | L={r['L']:.9f}, L-m={r['L_minus_m']:.9f}, normalized leader gap={r['gap']:+.9g}"
            stroke=' stroke="#201f18" stroke-width="1.5"' if r['n'] in (303,803,804,805,810) else ''
            out.append(f'<rect x="{x}" y="{yy}" width="15" height="9" rx="1" fill="{c}"{stroke}><title>{escape(tt)}</title></rect>')
    panel("Orientation-contact domains",110,lambda r:colors[r['phase']])
    x=55
    for c,k in colors.items():
        out.append(f'<rect x="{x}" y="453" width="14" height="10" rx="1" fill="{k}"/><text x="{x+20}" y="463" font-size="12">{c}</text>')
        x+=155
    panel("Normalized public-reference gap: (L − Lref) / sqrt(n)",510,lambda r:gapcolor(r['gap']))
    for x,v in [(55,-.000425),(220,0),(385,.000425)]:
        out.append(f'<rect x="{x}" y="852" width="14" height="10" fill="{gapcolor(v)}"/><text x="{x+20}" y="862" font-size="12">{v:+.6f}</text>')
    out.append('</g></svg>')
    return '\n'.join(out)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=BASE)
    ap.add_argument('--write',action='store_true')
    opts=ap.parse_args()
    t=time.monotonic()
    rows=scan(opts.input)
    print("scan_s",round(time.monotonic()-t,2),"phase",dict(Counter(r['phase'] for r in rows)))
    res=validate(rows)
    print("predictor",json.dumps(res))
    pairs=[r for r in rows if r['m']>=20 and r['donor_n_prev_sameS']]
    print("sameS",len(pairs),"phase_flip",sum(r['phase_flip_prev_sameS'] for r in pairs),"mean_abs_dL_minus_m",float(np.mean([abs(r['dL_minus_m_prev_sameS']) for r in pairs])))
    for n in (302,303,304,664,719,720,721,749,751,802,803,804,805,810,861,862,869,920,979):
        a=rows[n-1]
        print(n,a['m'],a['S'],round(a['L_minus_m'],8),round(a['gap'],8),a['phase'],[a[k] for k in ('n_orth','n_major','n_minor')],round(a['mode_deg'],4),a['rational_hint'],a['comp_123'],a.get('predict_phase','-'),round(a.get('predict_mode_deg',0),4))
        if n in (303,803,804,805,810):print("domain",n,a['comp_detail'])
    print("total_s",round(time.monotonic()-t,2),"score",sum(r['score'] for r in rows))
    if opts.write:
        keys=list(dict.fromkeys(k for a in rows for k in a))
        with open(OUT/'phase_map.csv','x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
        with open(OUT/'phase_model.json','x',encoding='utf-8') as f:
            json.dump(res,f,indent=2)
        with open(OUT/'phase_map.svg','x',encoding='utf-8') as f:
            f.write(svg(rows))
if __name__=='__main__':main()
