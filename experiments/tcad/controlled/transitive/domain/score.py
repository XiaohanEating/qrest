"""Score frozen transitions without passing annotations to the runner."""
from collections import Counter
from pathlib import Path
import study as s
import repair
import unseen


def coverage(d,rows):
    a,b=rows
    keys=[k for k,v in d['new'].items() if d['old'][k]!=v]
    if keys:
        nodes={'decoder_mode':'predictions','sampler_seed':'samples','decompose_errors':'dem'}
        return [k in b['reads'][nodes.get(k,'circuit')] for k in keys]
    kind=d['kind']
    target={'hidden':'GAIN','global':'GAIN','closed':'state','deep':'LEVEL',
            'attribute':'BOX','external':'FILE'}[kind]
    if kind in ('attribute','external'):
        # A binding to an object or path alone does not resolve a member or the file contents.
        return [False]
    code=b['state'].get('circuit',{})
    return ['__tcad_global__'+target in b['reads']['circuit'] or
            any(k.endswith(':'+target) and v!=a['state']['circuit'].get(k) for k,v in code.items())]


def score(d,m):
    a,b=d['runs'][m]
    start,end=d['refs']
    assert set(a['hashes'])==set(start['hashes'])==set(b['hashes'])==set(end['hashes'])
    label=[] if m=='mandala' else coverage(d,[a,b])
    wrong=b['hashes']!=end['hashes']
    return Counter(n=1,cold=int(a['hashes']!=start['hashes']),wrong=int(wrong),
        science=int((b['errors'],b['shots'])!=(end['errors'],end['shots'])),
        recovered=sum(label),edges=len(label),calls=len(b['calls']),extra=b.get('extra',0),
        repairs=b.get('repairs',0),confirmations=a.get('confirmations',0)+b.get('confirmations',0),
        equal_calls=sum(start['hashes'][k]==end['hashes'][k] for k in b['calls']),
        fields=sum(len(v) for v in b.get('fields',{}).values()),
        analysis=a.get('analysis',0)+b.get('analysis',0),seconds=a['seconds']+b['seconds'],
        warm=b['seconds'],size=b['size'])


def collect(split,cases):
    root=s.OUT/split
    methods=['current','recover','isolate','full']+(['mandala'] if split=='regression' else [])
    summary={}
    paths=set()
    for i,(key,kind,old,new,_) in enumerate(cases):
        path=root/kind/(key+'.json')
        assert path not in paths
        paths.add(path)
        d=s.read(path)
        assert (key,kind,old,new)==(d['key'],d['kind'],d['old'],d['new'])
        k=i%len(methods)
        assert list(d['runs'])==methods[k:]+methods[:k]
        if split=='regression':
            assert all(d['historical'].values())
        for m in methods:
            v=score(d,m)
            for group in ['all',kind]:
                summary.setdefault(group,{}).setdefault(m,Counter()).update(v)
    assert paths==set(root.glob('*/*.json'))
    assert len(paths)==(504 if split=='regression' else 310)
    return summary


if __name__=='__main__':
    result=dict(regression=collect('regression',repair.cases()),holdout=collect('holdout',unseen.cases()))
    out=s.OUT/'scores.json'
    if out.exists():
        assert result==s.read(out)
    else:
        s.write(out,result)
    for k,g in result.items():
        print(k)
        for kind,rows in g.items():
            print(kind,[(m,v['wrong'],v['science'],v['recovered'],v['edges']) for m,v in rows.items()])
