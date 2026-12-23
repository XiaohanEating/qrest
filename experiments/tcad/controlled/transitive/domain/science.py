"""Paired QEC decision checks, no fitting or selection."""
from itertools import combinations
import statistics as st
import numpy as np
import study as s
import fixtures as f
from tcad_incremental.workflows import stim_memory as w, quits_memory as q


def stim(key,cfg):
    def model(mult):
        c = w.build_circuit(dict(cfg,physical_error_rate=cfg['physical_error_rate']*mult),{})
        return c,w.build_dem(cfg,dict(circuit=c))
    old,stale = model(1)
    circuit,dem = model(2)
    def sample(seed):
        return w.sample_circuit(dict(cfg,sampler_seed=seed),dict(circuit=circuit))
    first,repeat,fresh = [sample(cfg['sampler_seed']+i) for i in (0,0,1)]
    def decode(x,d):
        pred = w.decode_samples(cfg,dict(samples=x,dem=d))
        return w.summarize_logical_failures(cfg,dict(samples=x,predictions=pred))['failures']
    a,b,c,d = [decode(x,y) for x,y in [(first,dem),(repeat,dem),(fresh,dem),(first,stale)]]
    return dict(key=key,cfg=cfg,samples=[s.artifact_digest(x) for x in [first,repeat,fresh]],
        dem=[s.artifact_digest(y) for y in (stale,dem)],errors=[int(v.sum()) for v in (a,b,c,d)],
        failures=[v.tolist() for v in (a,b,c,d)],changed=int((a!=d).sum()))


def rankings(rows):
    stats = {}
    for keys in [('physical_error_rate','shots'),('physical_error_rate','shots','rounds')]:
        pairs = []
        for a,b in combinations(rows,2):
            if any(a['cfg'][k]!=b['cfg'][k] for k in keys):
                continue
            diffs = [a['errors'][i]-b['errors'][i] for i in (0,3)]
            pairs.append(dict(ids=[a['key'],b['key']],diffs=diffs))
        stats['+'.join(keys)] = pairs
    return stats


def decoder(design):
    cfg = design['configuration']
    artifacts = f.reference(q.make_quits_memory_graph(),cfg)
    inp = {k:artifacts[k] for k in ('dem','samples')}
    vals = []
    for seed in [cfg['decoder_seed'],cfg['decoder_seed']+1]:
        y = q.decode_samples(dict(cfg,decoder_seed=seed),inp)
        vals.append(dict(seed=seed,changed=int(np.any(artifacts['predictions']!=y,axis=1).sum()),
            errors=int(np.any(y!=inp['samples']['observables'],axis=1).sum()),digest=s.artifact_digest(y)))
    return dict(id=design['id'],cfg=cfg,original=s.artifact_digest(artifacts['predictions']),
        errors=artifacts['logical_failure']['errors'],runs=vals)


def scale():
    data = s.read(s.ROOT/'results/scale-storage/paired.json')
    grouped = []
    for distance in data['distances']:
        for shots in data['shots']:
            rows = [r['methods'] for r in data['pairs'] if r['distance']==distance and r['shots']==shots]
            assert len(rows)==data['repeats_per_cell']
            methods = {}
            for m in rows[0]:
                assert all(r[m]['first']==r[m]['second']==r['direct']['first'] for r in rows)
                ratios = [r[m]['seconds']/r['direct']['seconds'] for r in rows]
                methods[m] = dict(gm=st.geometric_mean(ratios),range=[min(ratios),max(ratios)],
                    faster=sum(x<1 for x in ratios),bytes=st.median(r[m]['bytes_on_disk'] for r in rows),
                    seconds=st.median(r[m]['seconds'] for r in rows))
            grouped.append(dict(distance=distance,shots=shots,methods=methods))
    return grouped


if __name__=='__main__':
    root = s.OUT/'science'
    if not (root/'scale.json').exists():
        s.write(root/'scale.json',scale())
    if not (root/'stim.json').exists():
        rows = [stim(k,cfg) for k,cfg in f.designs()]
        s.write(root/'stim.json',dict(rows=rows,rankings=rankings(rows)))
    for d in s.read(s.MANIFEST)['designs']:
        target = root/'decoder'/(d['id']+'.json')
        if d['configuration'].get('decoder')=='BP-OSD' and not target.exists():
            s.write(target,decoder(d))
