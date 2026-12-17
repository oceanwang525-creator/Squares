import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
from decimal import Decimal as D
from collections import Counter,defaultdict
from time import perf_counter, sleep
import argparse,csv,hashlib,io,json,math
from score_union import split,transport,key,judge,mp,header

root=Path(ROOT).resolve()
scratch=root/'scratch_astra'
manifest=scratch/'gen_1/coord/gen1_baseline.json'
manifest_hash='15d11298ac692e500cc6500a648feb64609d712f106d9f623a1582dd44f2aa01'
columns=header.strip().split(',')
margin=D('1e-9')
groups=('dual_V','single_band','S1_3_slab','orth_cliff','frontier')

def require(ok,why):
    if not ok: raise ValueError(why)

def safe_scratch(path):
    p=Path(path).resolve()
    require(p.is_relative_to(scratch),f'not a scratch file: {p.name}')
    return p

def within_project(path):
    p=Path(path).resolve()
    require(p.is_relative_to(root),'input must be in project')
    return p

def digest(v): return hashlib.sha256(v).hexdigest()

def validated_group(raw,n):
    require(type(n) is int and 1<=n<=1000,'invalid expected n')
    require(raw.startswith(header) and raw.endswith('\n'),'header/trailing newline')
    rows=list(csv.reader(io.StringIO(raw),strict=True))
    require(rows and rows[0]==columns and len(rows)==n+1,'wrong row count/header')
    for id_,fields in enumerate(rows[1:]):
        require(len(fields)==6,'wrong column count')
        require(fields[:3]==[str(n*(n-1)//2+id_),str(n),str(id_)],'bad canonical IDs or group n')
        for f in fields[3:]:
            try: val=D(f)
            except Exception: raise ValueError('malformed numeric field') from None
            require(val.is_finite() and math.isfinite(float(val)),'nonfinite numeric field')

def files_and_freeze():
    b=manifest.read_bytes()
    require(digest(b)==manifest_hash,'frozen manifest hash changed')
    ma=json.loads(b)
    require(set(ma['selected'])==set(groups) and set(ma['heldout'])==set(groups),'stratum mismatch')
    selected={n for names in ma['selected'].values() for n in names}
    require(len(selected)==30,'selected groups not unique')
    for group in groups:
        s=ma['selected'][group]; h=ma['heldout'][group]
        require(len(s)==6 and len(h)==2 and len(set(h))==2 and set(h)<=set(s),'invalid holdout')
        require(all(type(i) is int and 1<=i<=1000 for i in s),'invalid n')
    require([r['n'] for r in ma['rows']]==list(range(1,1001)),'missing/malformed baseline records')
    p=root/ma['data']
    raw=p.read_bytes()
    meta=json.loads(p.with_suffix('.json').read_bytes())
    require(digest(raw)==ma['sha256']==meta['sha256'],'frozen CSV integrity failed')
    require(meta['valid']==[1000,1000] and meta['scores']==ma['raw_transport'],'data meta inconsistent')
    met=root/'contribution_checkout/poc/baseline/poc/src/squares/_official_metric.py'
    version=f'{digest(met.read_bytes())[:12]}-{mp.__version__}'
    require(ma['metric']==version,'metric/runtime fingerprint mismatch')
    cache={}
    for path in (root/f'merge-metric-{version}.jsonl',root/'.public-merge-inputs'/f'checked-{version}.jsonl'):
        with path.open(encoding='utf8') as f:
            for line in f:
                if not line.strip(): continue
                try: k,v=json.loads(line)
                except json.JSONDecodeError:
                    # Concurrent append may expose a partial final record. Pinned keys must still exist.
                    if not line.endswith('\n'): break
                    raise
                if k in cache: require(cache[k]==v,'conflicting cache for same metric hash')
                cache[k]=v
    text=raw.decode('utf8')
    modes=split(text),split(transport(text))
    all_vals=tuple(tuple(D(cache[key(block)]) for block in mode) for mode in modes)
    require(all(x.is_finite() and x>0 for m in all_vals for x in m),'nonfinite baseline side')
    totals=[sum(x/D(i).sqrt()-1 for i,x in enumerate(mode,1)) for mode in all_vals]
    require(totals==list(map(D,ma['raw_transport'])),'dual score cache vs manifest mismatch')
    for r in ma['rows']:
        n=r['n']
        require(D(r['L'])==max(x[n-1] for x in all_vals),f'baseline side drift at n={n}')
    return ma,modes,all_vals,selected

def evaluate(raw,n,old):
    """Standalone provisional sides. Combined transport is independently rerun on picked winners."""
    try:
        validated_group(raw,n)
    except (ValueError,csv.Error,OverflowError) as exc: return {'status':'malformed','error':str(exc)}
    try:
        ans=tuple(judge((n,b))[1] for b in (raw,transport(raw)))
    except Exception as exc: return {'status':'judge_error','error':str(exc)}
    if any(x is None for x in ans): return {'status':'infeasible','sides':ans}
    a=tuple(map(D,ans))
    require(all(x.is_finite() and x>0 for x in a),'non-finite judge return')
    win=all(x<o-margin for x,o in zip(a,old)) and max(a)<max(old)-margin
    norm=tuple((o-x)/D(n).sqrt() for x,o in zip(a,old))
    return {'status':'win' if win else 'no_gain','sides':list(map(str,a)),'gain':list(map(str,norm))}

def aggregate(choices,modes,sides):
    mode0,mode1=modes
    blocks=list(mode0)
    for n,(raw,_standalone) in choices.items(): blocks[n-1]=raw
    fulltext=header+''.join(b[len(header):] for b in blocks)
    merged=split(transport(fulltext))
    require(all(a==b for i,(a,b) in enumerate(zip(merged,mode1),1) if i not in choices),
            'full transport changed a group that was not replaced')
    deltas=[D(0),D(0)]; accepted={}
    for n,(raw,result) in choices.items():
        ref=tuple(v[n-1] for v in sides)
        checked=judge((n,merged[n-1]))[1]
        if checked is None: continue
        pair=(D(result['sides'][0]), D(checked))
        if min(o-x for o,x in zip(ref,pair))<=margin or max(ref)-max(pair)<=margin:continue
        deltas=[a+(o-x)/D(n).sqrt() for a,o,x in zip(deltas,ref,pair)]
        accepted[n]=[str(x) for x in pair]
    return accepted,deltas

def controls(modes,sides):
    # Repeatable negative controls exercise schema, geometry and minimum gain separately.
    selected=500
    old=tuple(x[selected-1] for x in sides)
    base=modes[0][selected-1]
    lines=base.splitlines(True)
    bad_id=lines.copy(); columns0=bad_id[2].split(','); columns0[0]='0'; bad_id[2]=','.join(columns0)
    overlap=lines.copy()
    overlap[2]=','.join(overlap[2].split(',')[:3]+overlap[1].split(',')[3:])
    nan=lines.copy(); nanc=nan[2].split(','); nanc[3]='NaN'; nan[2]=','.join(nanc)
    samples={'bad_id':(''.join(bad_id),'malformed'),'incomplete':(''.join(lines[:-1]),'malformed'),
             'nan':(''.join(nan),'malformed'),'overlap':(''.join(overlap),'infeasible'),
             'tied':(base,'no_gain')}
    positive=scratch/'coordinator/candidate-n500-reproduced.csv'
    if positive.is_file(): samples['known_positive']=(positive.read_text(encoding='utf8'),'win')
    for name,(raw,expected) in samples.items():
        r=evaluate(raw,selected,old)
        require(r['status']==expected,(name,r))
        if expected=='win':
            matched,fullgain=aggregate({selected:(raw,r)},modes,sides)
            require(selected in matched,'known positive full-file transport failed')
            r['full_replacement_gain']=list(map(str,fullgain))
        print('control',name,json.dumps(r),flush=True)

def audit_run(path,ma,modes,sides,selected):
    p=safe_scratch(path)
    spec=json.loads(p.read_bytes())
    require(spec.get('baseline_manifest_sha256')==manifest_hash,'run must pin this exact baseline manifest SHA')
    require(type(spec.get('treatment')) is str and spec['treatment'].strip(),'missing treatment label')
    require(spec.get('engine_fingerprint') and spec.get('environment_fingerprint') and spec.get('budget_fingerprint'),
            'missing engine/environment/budget fingerprint')
    require(isinstance(spec.get('attempts'),list) and spec['attempts'],'missing attempts')
    total=defaultdict(float); counts=Counter(); winners={}; attemptkeys=set()
    hold={n for vals in ma['heldout'].values() for n in vals}; coverage=set(); evidence_logs=[]
    detail=[]
    for a in spec['attempts']:
        n=a.get('n'); seed=a.get('seed')
        require(type(n) is int and n in selected and type(seed) is int,'attempt n or seed outside freeze')
        require((n,seed) not in attemptkeys,f'duplicate (n,seed): {n,seed}')
        attemptkeys.add((n,seed));coverage.add(n)
        for k in ['cpu_s','gpu_s']:
            x=a.get(k)
            require(type(x) in (int,float) and math.isfinite(x) and x>=0,f'invalid {k}')
            total[k]+=x
        require(a['cpu_s']+a['gpu_s']>0,'zero resource accounting for attempted run')
        if a.get('resource_log'):
            ev=safe_scratch(p.parent/a['resource_log'])
            require(ev.is_file(),'missing resource log')
            evidence_logs.append(ev.name)
        if not a.get('candidate'):
            require(a.get('state') in ('no_candidate','failed','timed_out'),'missing/no candidate state')
            counts[a['state']]+=1
            continue
        require(a.get('state')=='produced','candidate requires produced state')
        old=tuple(x[n-1] for x in sides)
        candidate_path=safe_scratch(p.parent/a['candidate'])
        raw=candidate_path.read_text(encoding='utf-8')
        r=evaluate(raw,n,old)
        counts[r['status']]+=1
        detail.append({'n':n,'seed':seed,'holdout':n in hold,'candidate':candidate_path.name,**r})
        if r['status']=='win':
            worst=max(map(D,r['sides']))
            if n not in winners or worst<max(map(D,winners[n][1]['sides'])): winners[n]=(raw,r)
    require(coverage==selected,'incomplete matrix: all 30 groups must be attempted')
    accepted,deltas=aggregate(winners,modes,sides) if winners else ({},[D(0),D(0)])
    # Only accepted full merged transport wins can contribute to report.
    refscore=list(map(D,ma['raw_transport']))
    projected=[x-y for x,y in zip(refscore,deltas)]
    hold_wins=sorted(set(accepted)&hold)
    worst_score_gain=max(refscore)-max(projected)
    strata={k:sum(n in accepted for n in v) for k,v in ma['selected'].items()}
    output={'treatment':spec['treatment'],'attempts':len(attemptkeys),
            'groups':len(coverage),'counts':counts,'unique_final_winners':accepted,
            'win_count_by_stratum':strata,'holdout_wins':hold_wins,
            'reported_seconds':total,'resource_log_names':sorted(set(evidence_logs)),
            'full_transport_failures':sorted(set(winners)-set(accepted)),
            'projected_dual_scores':list(map(str,projected)),
            'full_file_gain':list(map(str,deltas)),
            'worst_score_gain':str(worst_score_gain),
            'gain_per_reported_cpu_s':str(worst_score_gain/D(str(total['cpu_s']))) if total['cpu_s'] else None,
            'gain_per_reported_gpu_s':str(worst_score_gain/D(str(total['gpu_s']))) if total['gpu_s'] else None,
            'rows':detail}
    return spec,attemptkeys,output

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['baseline','controls','audit','ab'])
    ap.add_argument('inputs',nargs='*')
    cfg=ap.parse_args()
    t=perf_counter()
    ma,modes,sides,selected=files_and_freeze()
    print('baseline:',json.dumps({'score_dual':ma['raw_transport'],'groups':30,'holdouts':10,
                                   'sha256':ma['sha256'],'manifest_sha256':manifest_hash,'seconds':perf_counter()-t}),flush=True)
    if cfg.stage=='baseline':
        for n in sorted(selected):
            for m,v in zip(modes,sides):
                validated_group(m[n-1],n)
                require(D(judge((n,m[n-1]))[1])==v[n-1],f'fresh raw/transport mismatch: n={n}')
            print('fresh',n,*(str(v[n-1]) for v in sides),flush=True)
        print('Fresh independent official checks: 30/30 x 2; whole-file dual totals recomputed from 2,000 pinned hashes',flush=True)
    elif cfg.stage=='controls': controls(modes,sides)
    elif cfg.stage=='audit':
        require(len(cfg.inputs)==1,'audit needs one run JSON')
        print(json.dumps(audit_run(cfg.inputs[0],ma,modes,sides,selected)[2],indent=2))
    else:
        require(len(cfg.inputs)==2,'ab needs runs A.json and B.json')
        a,ka,ra=audit_run(cfg.inputs[0],ma,modes,sides,selected)
        b,kb,rb=audit_run(cfg.inputs[1],ma,modes,sides,selected)
        require(ka==kb,'unmatched A/B seed matrix')
        for field in ('environment_fingerprint','budget_fingerprint'):
            require(a[field]==b[field],f'unmatched A/B {field}')
        print(json.dumps({'A':ra,'B':rb,'incremental_worst_score_gain':
                          str(D(rb['worst_score_gain'])-D(ra['worst_score_gain']))},indent=2))

if __name__=='__main__': main()

