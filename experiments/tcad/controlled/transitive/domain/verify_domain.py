import numpy as np
import study as s
import statistics as st
from collections import defaultdict
from families import design_grid
from science import scale,rankings

z=s.OUT


def families():
    cells=defaultdict(list)
    for rep in range(3):
        for i,cfg in enumerate(design_grid()):
            row=s.read(z/'families'/str(rep)/f'{i}.json')
            assert cfg==row['cfg'] and rep==row['rep']
            a,b=[row['runs'][m] for m in ('direct','cached')]
            cells[(cfg['code'],cfg['shots'])].append((a,b))
    results=[]
    for (code,shots),pairs in sorted(cells.items()):
        n=len(pairs)//3
        ratios=[b['total']/a['total'] for a,b in pairs]
        results.append(dict(code=code,shots=shots,pairs=len(pairs),
          different=sum(not (a['first']==a['second']==b['first']==b['second']) for a,b in pairs),
          hits=sum(b['hits'] for a,b in pairs),
          gm=st.geometric_mean(ratios),faster=sum(r<1 for r in ratios),
          batches=[st.geometric_mean(ratios[i*n:i*n+n]) for i in range(3)]))
    return results


def science():
    assert scale()==s.read(z/'science/scale.json')
    study=s.read(z/'science/stim.json')
    rows=study['rows']
    assert len(rows)==62 and rankings(rows)==study['rankings']
    outcomes={}
    for name,pairs in study['rankings'].items():
        outcomes[name]=dict(n=len(pairs),reversed=sum(a*b<0 for a,b in (p['diffs'] for p in pairs)),
            tie_changed=sum((a==0)!=(b==0) for a,b in (p['diffs'] for p in pairs)))
    for r in rows:
        assert r['samples'][0]==r['samples'][1] and r['failures'][0]==r['failures'][1]
        assert [sum(v) for v in r['failures']]==r['errors']
        assert all(len(v)==r['cfg']['shots'] for v in r['failures'])
        assert sum(a!=b for a,b in zip(r['failures'][0],r['failures'][3]))==r['changed']
    decoder=[s.read(p) for p in (z/'science/decoder').glob('*.json')]
    assert len(decoder)==48
    return dict(stim_shots=sum(r['cfg']['shots'] for r in rows),
        new_sample_digest=sum(r['samples'][0]!=r['samples'][2] for r in rows),
        new_errors=sum(r['errors'][0]!=r['errors'][2] for r in rows),
        stale_errors=sum(r['errors'][0]!=r['errors'][3] for r in rows),
        changed_shots=sum(r['changed'] for r in rows),changed_designs=sum(r['changed']>0 for r in rows),
        rankings=outcomes,decoder_shots=sum(d['cfg']['shots'] for d in decoder),
        decoder_mismatch=[sum(d['original']!=d['runs'][i]['digest'] for d in decoder) for i in (0,1)])


def routing():
    cols=s.read(z/'columns.json')
    assert len(cols)==6 and all(c['n']==c['columns'] and not any(c[k] for k in ('duplicates','misaligned','unknown','wrong_prior')) for c in cols)
    report=[]
    for c in cols:
        path='routing/'+str(c['t'])+'-'+str(c['p'])+'.json'
        a,b=[s.read(root/path) for root in [z,z/'recheck']]
        assert all(a[k]==b[k] for k in a if k!='seconds')
        expected=np.any(np.asarray(a['predictions'])!=np.asarray(a['observables']),axis=1)
        assert expected.tolist()==a['failures'] and int(expected.sum())==a['errors']
        cold=s.read(z/'routing'/f"{c['t']}-0.0002.json")
        report.append(dict(t=c['t'],noise=c['p'],errors=a['errors'],shots=a['shots'],
            reused_errors=cold['errors'],prediction_delta=int(np.any(np.asarray(cold['predictions'])!=a['predictions'],axis=1).sum())))
    return report


if __name__=='__main__':
    out=z/'domain-summary.json'
    result=dict(science=science(),routing=routing(),families=families())
    if not out.exists():
        s.write(out,result)
    assert s.read(out)==result
