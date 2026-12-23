import sys
from pathlib import Path
import study as s
import fixtures as f
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import recover

@pytest.mark.parametrize("kind,node,key",[("helper","predictions","decoder_mode"),("seed","samples","sampler_seed")])
def test_resolves_argument(kind,node,key):
    graph=f.graph(kind,0)
    assert key not in graph.producers[node].reads
    g,_=recover.recover(graph,True)
    assert key in g.producers[node].reads


def test_nested_global_changes_only_circuit_source(monkeypatch):
    graph=f.graph('hidden',0)
    monkeypatch.setattr(f,'GAIN',1)
    a,_=recover.recover(graph,True)
    monkeypatch.setattr(f,'GAIN',2)
    b,_=recover.recover(graph,True)
    assert [n for n,p in a.producers.items() if p.implementation!=b.producers[n].implementation]==['circuit']


def test_unknown_preserved():
    graph=f.graph('dynamic',0)
    a,_=recover.recover(graph,True)
    b,_=recover.recover(graph,False)
    assert a.producers['circuit'].unresolved_accesses
    assert not b.producers['circuit'].unresolved_accesses


def test_recursive_helper_terminates():
    def recursive(cfg):
        if cfg['call_again']:
            return recursive(cfg)
        return cfg['fallback']
    def root(cfg,inputs):
        return recursive(cfg)
    from tcad_incremental.evidence import Producer
    keys,_,_=recover.summarize(Producer('node',root))
    assert keys=={'call_again','fallback'}
