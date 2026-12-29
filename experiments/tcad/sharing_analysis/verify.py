"""Reconstruct partitions from plain inputs and a manual stage recipe, independently of the planner."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,math,re,itertools
from statistics import geometric_mean
import numpy as np

project=Path(__file__).resolve().parents[3]
root=project/'research/tcad-incremental-2026-12-20/results/sharing'
read=lambda path:json.loads(path.read_text(encoding='utf-8-sig'))
fingerprint=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
spec=read(root/'manifest.json')
stats=read(root/'statistics.json')

def identities(f,c):
    if f=='Surface':
        circuit=(c['distance'],c['rounds'],c['physical_error_rate'])
        model=(c['distance'],c['rounds'],c['prior'],c['decompose_errors'])
        decoder=()
        output={}
    else:
        output={'code':c['code']}
        circuit=(c['code'],c['rounds'],c['extractor'],c['noise'])
        model=(circuit,c['decompose_errors'])
        decoder=(c['decoder'],c['decoder_seed'])
    batch=(circuit,c['sampler_seed'],c['shots'])
    prediction=(model,batch,decoder)
    output.update(circuit=circuit,dem=model,samples=batch,predictions=prediction,
        logical_failure=(prediction,batch))
    return output

def check():
    files={**spec['source'],**stats['source']}
    assert all(fingerprint(project/p)==v for p,v in files.items())
    assert not list((root/'exceptions').glob('*.json'))
    assert len(list((root/'runs').glob('*.json')))==288
    seen=defaultdict(list)
    counts=Counter()
    obs=defaultdict(list)
    weights=[]
    for w in spec['rows']:
        for batch in range(3):
            z=read(root/'runs'/f"{batch}-{w['id']:03}.json")
            assert (z['id'],z['batch'])==(w['id'],batch)
            assert set(spec['methods'])==set(z['runs'])
            seq=w['requests']
            assert len(seq)==len(z['reference'])
            bij={m:({}, {}) for m in ('stage','whole','dataset')}
            direct=0
            cost=defaultdict(list)
            for i,c in enumerate(seq):
                keys=identities(w['family'],c)
                assert set(keys)==set(z['reference'][i])-{'qubits'}
                for u,key in keys.items():
                    direct+=1
                    cost[(u,key)].append(z['reference'][i][u]['seconds'])
                    common=tuple(sorted(c.items()))
                    sample=tuple(sorted((a,b) for a,b in c.items() if a not in ('decoder','prior','decoder_seed','decompose_errors')))
                    for name,form in [('stage',key),('whole',common),('dataset',sample if u in ('code','circuit','samples') else i)]:
                        tag=z['classes'][name][i][u]
                        left,right=bij[name]
                        assert left.setdefault((u,form),tag)==tag and right.setdefault(tag,(u,form))==(u,form)
            assert z['runs']['direct']['calls']==direct
            assert z['runs']['all']['calls']==len(cost)==z['runs']['explicit']['calls']
            weight=1-sum(sum(a)/len(a) for a in cost.values())/sum(map(sum,cost.values()))
            weights.append(weight)
            counts['demands']+=direct
            counts['k']+=len(cost)
            counts['full']+=len(bij['whole'][0])
            counts['requests']+=len(seq)
            for name,v in z['runs'].items():
                assert v['wrong']==[] and v['summary']==0
                counts['artifact_comparisons']+=direct
                counts['summary_comparisons']+=len(seq)
                counts['timed_plans']+=1
                obs[name].append(z['runs']['qrest']['wall']/v['wall'])
            seen[w['template']].append((w['medium'],batch))
    expected=set(itertools.product(['ram','file'],range(3)))
    assert len(seen)==48 and all(set(g)==expected and len(g)==6 for g in seen.values())
    assert abs(np.mean(weights)-stats['overall']['stage']['weighted_macro'])<1e-10
    for name,values in obs.items():
        dst=stats['overall']['times'][name]
        assert dst['win']==sum(x<1 for x in values)
        assert abs(dst['ratio']-geometric_mean(values))<1e-10
        blocks=np.log(values).reshape(48,6).mean(axis=1)
        means=np.random.default_rng(20261225).choice(blocks,(10000,48)).mean(axis=1)
        assert np.allclose(np.exp(np.quantile(means,[.025/8,1-.025/8])),dst['timing']['simultaneous'],rtol=1e-5)
    return dict(counts=counts,templates=len(seen),checksums=len(files),source=fingerprint(Path(__file__)),
        intervals_verified=len(obs)-1,manual_partitions=['whole','dataset','stage'],
        raw_artifact_check='Stored per-method comparison results, not a second simulation.',
        statistics=fingerprint(root/'statistics.json'),success=True)

if __name__=='__main__':
    result=check()
    print(result)
    (root/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')

