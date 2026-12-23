"""Recompute matched statistics from per-request records, with no time filtering."""
import json
import statistics as st
import numpy as np
import four
import repair
import study as s
import fixtures as f


def sequences(path,methods):
    result = {}
    for method in methods:
        by_group = {}
        for group,project,ids in s.groups():
            data = s.read(path/method/(group+'.json'))
            rows = data['rows']
            assert ids==[r['id'] for r in rows] and data['variant']==method
            probes = data['probes']
            width = len(rows[0]['status'])
            assert bool(probes)==four.METHODS[method][1]
            assert all(set(r['reference'])==set(r['status'])==set(r['hashes']) for r in rows)
            anchor = width if probes else 0
            work = sum(v!='reused' for r in rows for v in r['status'].values())
            by_group[group] = dict(requests=len(rows),equal=sum(r['reference']==r['hashes'] for r in rows),
                workflow=work,anchor=anchor,interventions=len(probes),failed=sum(t['status']!='executed' for t in probes),
                total=work+anchor+len(probes),written=sum(r['store']['bytes_written'] for r in rows),
                setup=data['setup_s'],seconds=data['total_s'])
        result[method] = dict(groups=by_group,**{k:sum(g[k] for g in by_group.values()) for k in by_group[group]})
    return result


def ratios(values):
    return dict(gm=st.geometric_mean(values),minimum=min(values),maximum=max(values),
                faster=sum(v<1 for v in values),n=len(values),values=values)


def timing():
    assert four.snapshot()==s.read(four.ROOT/'manifest.json')
    batches = [sequences(four.ROOT/str(b),four.METHODS) for b in range(3)]
    paired = {}
    for m in list(four.METHODS)[1:]:
        for ref in ('conservative','static_isolation'):
            if ref==m:
                continue
            values = [b[m]['groups'][g]['seconds']/b[ref]['groups'][g]['seconds']
                      for b in batches for g,_,_ in s.groups()]
            paired[m+'/'+ref] = ratios(values)
    return dict(batches=batches,paired=paired)


def effects(values):
    rng = np.random.default_rng(20261221)
    samples = rng.choice(values,size=(2000,len(values))).mean(axis=1)
    return dict(mean=st.mean(values),interval=np.quantile(samples,[.025,.975]).tolist())


def faults():
    items = [s.read(s.OUT/'repair'/kind/(key+'.json')) for key,kind,*_ in repair.cases()]
    assert len(items)==504
    def aggregate(rows,m):
        def score(d):
            v = d['runs'][m]
            ref = d['reference']
            bad = v['initial']!=ref
            wrong = v['final']!=ref
            attempts = v['repairs']
            assert set(v['wrong_hits'])=={k for k in ref if v['status'][k]=='reused' and v['initial'][k]!=ref[k]}
            assert v['shots']==d['shots']
            return dict(n=1,wrong_hits=len(v['wrong_hits']),initial=bad,alerts=v['alert'],attempts=attempts,
                success=attempts and bad and not wrong,missed=bad and not v['alert'],unnecessary=attempts and not bad,
                extra=v['extra_nodes'],extra_s=v['extra_s'],final=wrong,science=v['errors']!=d['errors'],
                wall=v['wall_s'],delta=(v['errors']-d['errors'])/d['shots'])
        parts = [score(d) for d in rows]
        stats = {k:sum(v[k] for v in parts) for k in parts[0] if k!='delta'}
        if len(rows)==62:
            stats['rate_effect'] = effects([v['delta'] for v in parts])
        return stats
    result = {}
    for kind in ['all','original',*f.SCENARIOS]:
        rows = [d for d in items if kind=='all' or d['kind']==kind]
        result[kind] = {m:aggregate(rows,m) for m in repair.METHODS}
        result[kind]['prevented'] = sum(d['runs']['recovery']['initial']!=d['reference'] and
                                        d['runs']['isolation']['initial']==d['reference'] for d in rows)
    return result


def tools():
    summary = {}
    paired = []
    for i,kind in enumerate(['original']*7+['explicit','helper','global','snapshot','version']):
        d = s.read(s.OUT/'tools'/f'{i}-{kind}.json')
        group = summary[str(i)+'-'+kind] = {}
        ref = d['reference']['rows']
        assert [v['key'] for v in ref]==[key for key,_ in f.designs()]*(1 if i<7 else 2)
        for m,v in d['results'].items():
            if 'unavailable' in v:
                group[m] = v
                continue
            for a,b in zip(v['rows'],ref,strict=True):
                assert (a['key'],a['phase'],a['shots'])==(b['key'],b['phase'],b['shots'])
                assert bool(a['different'])==(a['hashes']!=b['hashes'])
            group[m] = dict(seconds=v['seconds'],bytes=v['bytes'],warm_errors=sum(bool(a['different']) for a in v['rows'][:-62]),
                wrong=sum(bool(a['different']) for a in v['rows'][-62:]),
                science=sum(a['errors']!=b['errors'] for a,b in zip(v['rows'][-62:],ref[-62:])),
                repairs=sum(a['repairs'] for a in v['rows'][-62:]))
        if i<7:
            paired.append(group['ours']['seconds']/group['mandala']['seconds'])
    return dict(groups=summary,paired=ratios(paired))


if __name__=='__main__':
    old = [sequences(s.ROOT/f'results/controlled-p0-conda-{b}',list(four.METHODS)[1:]) for b in (1,2,3)]
    out = s.OUT/'summary.json'
    result = dict(previous=old,timing=timing(),faults=faults(),tools=tools())
    if out.exists():
        assert s.read(out)==result
    else:
        s.write(out,result)
