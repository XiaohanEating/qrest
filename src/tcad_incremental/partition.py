"""Compile a finite sequence into role-preserving stage equivalence classes."""
from collections import Counter
from dataclasses import dataclass
from .serialization import digest_value

@dataclass
class Partition:
    rows: list
    multiplicity: Counter
    inputs: dict

def project(graph, requests, environment, mode='stage'):
    """Local class numbers are scoped to this graph and execution, never shared."""
    if mode not in ('stage','whole','dataset','direct'):
        raise ValueError(mode)
    labels={}
    classes=[]
    inputs={}
    counts=Counter()
    unresolved=graph.conservative_closure
    for i,c in enumerate(requests):
        ids={}
        for u in graph.topological_order:
            p=graph.producers[u]
            full=(mode=='whole')
            dataset=mode=='dataset' and u in ('code','circuit','samples')
            if u in unresolved or mode=='direct' or (mode=='dataset' and not dataset):
                key=(u,'private',i)
            else:
                if full:
                    fields=sorted(c)
                elif dataset:
                    fields=sorted(set(c)-{'decoder','decoder_seed','prior','decompose_errors'})
                else:
                    fields=sorted(p.reads)
                values=tuple((k,k in c,c.get(k)) for k in fields)
                prev=tuple((v,ids[v]) for v in p.predecessors)
                key=(u,digest_value((environment,p.implementation,values,prev,p.stochastic)))
            label=labels.setdefault(key,len(labels))
            ids[u]=label
            counts[label]+=1
            inputs[label]=tuple(ids[v] for v in p.predecessors)
        classes.append(ids)
    return Partition(classes,counts,inputs)

def admit(remaining, compute, load, store):
    return remaining>0 and remaining*(compute-load)>store

