"""Audit stand-alone timings and estimate surface-code suppression with exact intervals."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
from scipy.stats import beta
import hashlib,json,sys

root=Path(__file__).resolve().parents[3]
base=root/'research/tcad-incremental-2026-12-20/results/scalability'
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def cp(x,n,alpha):
    return [float(beta.ppf(alpha/2,x,n-x+1)) if x else 0.,
            float(beta.isf(alpha/2,x+1,n-x)) if x<n else 1.]
def main(preview=False):
    manifest=read(base/'manifest.json')
    assert all(hashlib.sha256((root/f).read_bytes()).hexdigest()==z for f,z in manifest['source'].items())
    bad=list((base/'exceptions').glob('*.json'))
    assert not bad,bad
    raw={}
    out={}
    simplification={}
    records=0
    shots=Counter()
    for name,cell in manifest['rows'].items():
        rows=cell['requests']
        refs=None
        n=len({(c['d'],c['p'],c['prior']) for c in rows})
        k=len({(c['d'],c['p']*c['prior']) for c in rows})
        simplification[name]=dict(model_recipes=n,exact_model_inputs=k,stage_mergers=2*(n-k))
        raw[name]={}
        assert len({tuple(c.items()) for c in rows})==len(rows)
        out[name]={}
        for m in cell['methods']:
            p=base/'runs'/f'{name}-{m}.json'
            if preview and not p.exists():continue
            v=read(p)
            assert len(v['rows'])==len(rows)
            assert sum(v['calls'].values())+sum(v['hits'].values())==6*len(rows)
            assert all(0<=z[0]<=c['shots'] for c,z in zip(rows,v['rows'],strict=True))
            assert v['sample_peak']<=2**23 if m=='capped' else True
            if refs is None:refs=v['rows']
            assert refs==v['rows'],(name,m)
            raw[name][m]=v
            out[name][m]={k:x for k,x in v.items() if k!='rows'}
            out[name][m].update(hits_total=sum(v['hits'].values()),producer_calls=sum(v['calls'].values()),
                associated_checks=len(rows)*3)
            records+=len(rows)
            shots[name]+=sum(c['shots'] for c in rows)
        if 'direct' in out[name]:
            for v in out[name].values():v['ratio']=v['seconds']/out[name]['direct']['seconds']
    if not preview:assert len(list((base/'runs').glob('*.json')))==35
    rows=manifest['rows']['suppression']['requests']
    sc=out['suppression']
    science={}
    if 'direct' in sc or raw['suppression']:
        result=next(iter(raw['suppression'].values()))['rows']
        cohort=defaultdict(list)
        differences=defaultdict(list)
        samples={}
        for c,z in zip(rows,result,strict=True):
            p,d,prior,seed,L=[c[k] for k in ('p','d','prior','seed','shots')]
            assert samples.setdefault((d,p,seed),z[1])==z[1]
            cohort[p,d,prior].append((seed,z[0],L))
        assert len(samples)==80 and len(set(samples.values()))==80
        for p,d in product((20,30,40,60),(3,5,7,9,11)):
            ds={}
            for prior in (15,20,25):
                slots=cohort[p,d,prior]
                assert len(slots)==4 and len({s for s,_,_ in slots})==4
                err=sum(e for _,e,_ in slots)
                n=sum(n for _,_,n in slots)
                ds[prior]=dict(errors=err,shots=n,rate=err/n,wilson_not_used=True,
                    ci=cp(err,n,.05),simul=cp(err,n,.05/20) if prior==20 else None,
                    by_seed=[e for _,e,_ in slots])
            science[p,d]=ds
        risk={}
        for p in (20,30,40,60):
            large,small=science[p,11][20],science[p,3][20]
            risk[p]=dict(ratio=large['rate']/small['rate'],
                bound=[large['simul'][0]/small['simul'][1],large['simul'][1]/small['simul'][0]])
        science=dict(grids=[dict(p=p/10000,d=d,priors=val) for (p,d),val in science.items()],risk=risk,
            unique_samples=len(samples),physical_shots=65536*len(samples),predictions=65536*len(result))
    out=dict(complete=not preview,conditions=out,records=records,shots=shots,science=science,
        exact_composed_prior=simplification,
        failures=len(bad),hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (base/'runs').glob('*.json')})
    if not preview:(base/'statistics.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    for k,v in out['conditions'].items():print(k,[(m,round(z['seconds'],3),z['producer_calls'],round(z.get('ratio',0),3)) for m,z in v.items()])
    print('exact prior normalization',simplification)
    if science:print(science['risk']);print([(r['p'],r['d'],r['priors'][20]['errors']) for r in science['grids']])
if __name__=='__main__':main('--preview' in sys.argv)
