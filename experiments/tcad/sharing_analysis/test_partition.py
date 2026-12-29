"""Properties of stage identities, private closure and local planning."""
import sys
from pathlib import Path
from dataclasses import replace
from itertools import product
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sharing'))
from workloads import graph, matrix, Producer, DependencyGraph
from tcad_incremental.partition import project, admit
from tcad_incremental.evidence import UnresolvedAccess
from tcad_incremental.restricted import certify

def test_example():
    g=graph('Surface')
    seq=[dict(distance=5,rounds=3,shots=256,decompose_errors=True,
              physical_error_rate=p,prior=q,sampler_seed=seed)
         for p,q,seed in ((.01,.01,7),(.01,.02,7),(.01,.02,8),(.02,.02,8))]
    plan=project(g,seq,'E')
    a,b,c,d=plan.rows
    assert len(plan.multiplicity)==15
    assert len(project(g,seq,'E','whole').multiplicity)==20
    assert a['circuit']==b['circuit']==c['circuit']!=d['circuit']
    assert a['samples']==b['samples']!=c['samples']!=d['samples']
    assert a['dem']!=b['dem']==c['dem']==d['dem']
    assert plan.inputs[b['predictions']]==(b['dem'],b['samples'])
    assert len({row['predictions'] for row in plan.rows})==4

def test_dominance_and_private_occurrences():
    for w in matrix()[::2]:
        g=graph(w['family'])
        uncertain=replace(g.producers['dem'],unresolved_accesses=(UnresolvedAccess('dem','external'),))
        private=DependencyGraph([uncertain if p.name=='dem' else p for p in g.producers.values()])
        seq=w['requests']*2
        for graph_ in (g,private):
            coarse=project(graph_,seq,'E','whole')
            fine=project(graph_,seq,'E')
            assert sum(fine.multiplicity.values())==len(seq)*len(g.producers)
            mapping={}
            for a,b in zip(coarse.rows,fine.rows):
                for u,k in a.items():
                    assert mapping.setdefault(k,b[u])==b[u]
            for u in graph_.conservative_closure:
                assert len({x[u] for x in fine.rows})==len(seq)
            assert fine.rows[0]['samples']==fine.rows[len(seq)//2]['samples']

def optional(c,x):return c.get('p',None)
def test_absent_key_is_distinct():
    g=DependencyGraph([certify(Producer('u',optional))])
    a,b,c=project(g,[{},dict(p=None),{}],'E').rows
    assert a==c and a!=b
    with pytest.raises(ValueError):project(g,[],'E','bad')

def test_admission_matches_exhaustive_constant_cost():
    for m,c,l,s in product(range(5),repeat=4):
        # After the initial compute choose the first admission point, or never.
        costs=[j*c+s+(m-j)*min(c,l) for j in range(m)]+[m*c]
        assert admit(m,c,l,s)==(min(costs)<m*c)
        if admit(m,c,l,s):assert costs[0]==min(costs)

