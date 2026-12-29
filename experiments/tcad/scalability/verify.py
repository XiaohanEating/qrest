"""Independent count and sample-store reconstruction from the frozen request order."""
from collections import Counter
from pathlib import Path
import hashlib,json
import math
from scipy.stats import binom

root=Path(__file__).resolve().parents[3]/'research/tcad-incremental-2026-12-20/results/scalability'
def load(f):return json.loads((root/f).read_text(encoding='utf-8-sig'))

def sample_lifetime(seq,limit=None):
    key=lambda c:(c['d'],c['p'],c['seed'],c['shots'])
    size=lambda x:x[3]*(1+(x[0]*(x[0]**2-1)+7)//8)
    last={key(c):i for i,c in enumerate(seq)}
    live={}
    generation=evictions=bytes_live=peak=0
    for i,c in enumerate(seq):
        k=key(c)
        if k in live:
            if last[k]==i:
                del live[k]
                bytes_live-=size(k)
            else:live[k]=i
            continue
        generation+=1
        if last[k]==i or (limit is not None and size(k)>limit):continue
        if limit is not None:
            while bytes_live+size(k)>limit:
                old=min(live,key=live.get)
                del live[old]
                bytes_live-=size(old)
                evictions+=1
        live[k]=i
        bytes_live+=size(k)
        peak=max(peak,bytes_live)
    assert not live and bytes_live==0
    return generation,evictions,peak

def check():
    m=load('manifest.json')
    final=load('statistics.json')
    assert final['complete']
    for file,value in final['hashes'].items():
        assert hashlib.sha256((root/'runs'/file).read_bytes()).hexdigest()==value
    law=load('law.json')
    assert hashlib.sha256(Path(__file__).with_name('quotient.py').read_bytes()).hexdigest()==law['source']
    assert law['real_seeded_disagreements']==30 and law['tiny_checks']==3072
    assert len(law['separator_case']['different'])==4
    assert law['content']['total']==204 and law['content']['native_witness_total']==936
    checks=Counter()
    for cell,conditions in m['rows'].items():
        seq=conditions['requests']
        n=len(seq)
        identities=[(c['d'],c['p'],c['prior'],c['seed'],c['shots']) for c in seq]
        assert len(set(identities))==n
        ref=load(f'runs/{cell}-direct.json')['rows']
        circuit=len({(d,p) for d,p,k,s,L in identities})
        model=len({(d,p,k) for d,p,k,s,L in identities})
        composed=Counter()
        for d,p,k,_,_ in identities:
            composed[d,p*k]+=1
        certificate=final['exact_composed_prior'][cell]
        assert certificate==dict(model_recipes=model,exact_model_inputs=len(composed),
            stage_mergers=2*(model-len(composed)))
        checks['composed_prior_partitions']+=1
        for label in conditions['methods']:
            z=load(f'runs/{cell}-{label}.json')
            assert z['rows']==ref
            checks['matched_requests']+=len(ref)
            checks['matched_arrays']+=3*len(ref)
            c=circuit if label!='direct' else n
            b=model if label in ('capped','qrest') else n
            s,e,v=(n,0,0) if label=='direct' else sample_lifetime(seq,8*2**20 if label=='capped' else None)
            assert z['calls']==dict(circuit=c,dem=b,matcher=b,samples=s,predictions=n,summary=n)
            assert z['evictions'].get('samples',0)==e and z['sample_peak']==v
            assert 0<=z['plan_s']<=z['seconds'] and z['rss_peak']>0
            assert math.isclose(z['seconds']+z['verify_s'],z['outer'],rel_tol=1e-12)
            assert 0 < sum(z['compute_s'].values()) <= z['seconds']
            checks['sample_lifetimes']+=1
        checks['complete_comparisons']+=1
    assert checks['sample_lifetimes']==35
    for r in final['science']['grids']:
        for z in r['priors'].values():
            assert z['errors']==sum(z['by_seed']) and z['shots']==262144
            x,n=z['errors'],z['shots']
            assert math.isclose(z['rate'],x/n)
            intervals=[(z['ci'],.05)]
            if z['simul'] is not None:intervals.append((z['simul'],.05/20))
            for (lo,hi),alpha in intervals:
                assert 0<=lo<=x/n<=hi<=1
                assert math.isclose(binom.sf(x-1,n,lo),alpha/2,rel_tol=1e-8) if x else lo==0
                assert math.isclose(binom.cdf(x,n,hi),alpha/2,rel_tol=1e-8) if x<n else hi==1
                checks['binomial_intervals']+=1
    for p,ratio in final['science']['risk'].items():
        by_dist={r['d']:r['priors']['20'] for r in final['science']['grids'] if round(r['p']*10000)==int(p)}
        a,b=by_dist[11],by_dist[3]
        assert math.isclose(ratio['ratio'],a['errors']/b['errors'])
        for expected,value in zip((a['simul'][0]/b['simul'][1],a['simul'][1]/b['simul'][0]),ratio['bound']):
            assert math.isclose(expected,value)
        checks['paired_risk_ratios']+=1
    return dict(success=True,checks=checks,hashes_verified=len(final['hashes']),
        note='Timing, resource and output digests are original measurements. Counting and lifetime checks are independently reconstructed.')
if __name__=='__main__':
    verification=check()
    print(verification)
    (root/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf8')
