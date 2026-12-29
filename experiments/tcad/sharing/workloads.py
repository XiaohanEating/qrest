"""Nested sampling of legal design spaces and six request patterns."""
from pathlib import Path
from dataclasses import replace
import json, sys, os, random
from itertools import product
from collections import Counter
here=Path(__file__).resolve().parent
project=here.parents[2]
sys.path.insert(0,str(project/'src'))
from tcad_incremental.workflows import quits_memory as q, stim_memory as w
from tcad_incremental.evidence import Producer, DependencyGraph
from tcad_incremental.restricted import certify
from tcad_incremental.serialization import digest_value

base=project/'research/tcad-incremental-2026-12-20'
root=base/'results/sharing'
methods=['direct','whole','dataset','mandala','explicit','all','count','helix','qrest']
modes=['physical','decoder','joint','refine','revisit','mixed']
families=['Surface','BB','HGP','QLP']
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    temp=p.with_suffix('.pending')
    temp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False),encoding='utf8')
    temp.replace(p)

def distinct(fam,j,i):
    # Physical templates use legal tuples from the design corpus.
    if fam=='Surface':
        cfg=dict(w.DEFAULT_CONFIGURATION,distance=(3,5)[j],shots=(256,1024)[j],
            rounds=(2,3,5)[(i//2+j)%3],physical_error_rate=(.001,.01)[i%2],prior=.001)
    else:
        cfg=dict(q.DEFAULT_QUITS_CONFIGURATION,code=fam,shots=(64,256)[j],
            rounds=(2,3)[(j+i//2)%2],noise=('SD6','SI1000')[i%2],
            extractor=('zxcoloration','custom' if fam=='BB' else 'cardinal')[(j+i//4)%2],
            decoder='BP-OSD',decompose_errors=False)
    return cfg

def make(fam,j,mode):
    def candidate(i):
        c=distinct(fam,j,i if mode in ('physical','joint') else 0)
        if mode in ('decoder','joint','mixed'):
            if fam=='Surface':c['prior']=(.001,.003,.01,.02,.05,.1)[i]
            else:
                c['decoder_seed']=13+i
                if fam!='BB' and i%2:c.update(decoder='PyMatching',decompose_errors=True,decoder_seed=13)
        if mode=='refine':c.update(shots=c['shots']*(1+i%2),sampler_seed=7+i)
        if mode=='revisit':c=distinct(fam,j,i%2)
        if mode=='mixed':
            c['sampler_seed']=7+i//2
            if i==3:c=distinct(fam,j,1)
        return c
    n=(4,6)[(modes.index(mode)//2+j+families.index(fam))%2]
    a=[candidate(i) for i in range(n)]
    if mode=='mixed':a[-1]=a[0].copy()
    return a

def matrix():
    rows=[]
    for i,(fam,mode,j) in enumerate(product(families,modes,range(2))):
        configs=make(fam,j,mode)
        order='original' if (modes.index(mode)+j+families.index(fam))%2==0 else 'shuffled'
        if order=='shuffled':random.Random(2718+i).shuffle(configs)
        for medium in ('ram','file'):
            rows.append(dict(id=len(rows),template=i,family=fam,mode=mode,medium=medium,
                order=order,requests=configs))
    return rows

def prior_model(c,x):
    tmp=dict(distance=c['distance'],rounds=c['rounds'],physical_error_rate=c['prior'])
    return w.build_dem(dict(decompose_errors=c['decompose_errors']),dict(circuit=w.build_circuit(tmp,{})))

def graph(fam):
    if fam!='Surface':return q.make_quits_memory_graph()
    stages=w.make_stim_memory_graph().producers
    stages['dem']=replace(stages['dem'],produce=prior_model,implementation='prior-dem',
        reads=('distance','rounds','prior','decompose_errors'),predecessors=())
    return DependencyGraph(list(stages.values()))

def closure(g):
    keys={}
    for u in g.topological_order:
        p=g.producers[u]
        keys[u]=set(p.reads)
        for parent in p.predecessors:keys[u]|=keys[parent]
    return keys

def locked(fam,cfg):
    return tuple(sorted(cfg.items()))

