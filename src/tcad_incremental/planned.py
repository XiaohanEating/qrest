"""Serial campaigns over pure stages with stable, independently certified dependencies.

Keys name complete recipes recursively. Non-materialized outputs never need
serialization. The store is private to a campaign. Only use trusted local data.
"""
from collections import Counter, defaultdict
from time import perf_counter as clock
from .serialization import digest_value, dump_artifact, load_artifact, artifact_equal, sha256_bytes
from .baselines.dynamic import AccessTrackingDict
from .errors import ArtifactRepresentationError
import os

def project(cfg, names):
    return tuple((k,k in cfg,cfg.get(k)) for k in sorted(names))

def run(graph, requests, root, env, policy='cost', audit=True):
    """Consume a fixed order. Caller certifies pure stages and explicit RNG state."""
    if policy not in ('cost','all','direct'):
        raise ValueError(policy)
    root.mkdir(parents=True,exist_ok=False)
    times=Counter()
    events=[]
    outputs=[]
    completions=[]
    def measure(label,fn):
        t=clock()
        value=fn()
        times[label]+=clock()-t
        return value
    start=clock()
    plan=[]
    future=Counter()
    order=graph.topological_order
    if policy!='direct':
        t=clock()
        for cfg in requests:
            ids={}
            for name in order:
                p=graph.producers[name]
                recipe=(env,name,p.implementation,p.evidence_record(),p.stochastic,
                        project(cfg,p.reads),tuple((k,ids[k]) for k in p.predecessors))
                ids[name]=measure('hash',lambda:digest_value(recipe))
                future[ids[name]]+=1
            plan.append(ids)
        times['analysis']=clock()-t-times['hash']
    cache={}
    quarantine=set()
    observed=defaultdict(dict)
    for i,cfg in enumerate(requests):
        data={}
        blocked=quarantine.union(graph.conservative_closure) if policy!='direct' else set()
        for name in order:
            p=graph.producers[name]
            inputs={k:data[k] for k in p.predecessors}
            if policy=='direct':
                data[name]=measure('compute',lambda:p.produce(cfg,inputs))
                if not p.contract(data[name]): raise ValueError(name)
                continue
            key=plan[i][name]
            future[key]-=1
            row=dict(index=i,name=name,key=key,remaining=future[key],hit=False,alert=False,stored=False)
            events.append(row)
            if blocked.intersection(inputs): blocked.add(name)
            t=clock()
            history=observed[(name,cfg.get('code',cfg.get('distance')),cfg.get('shots'))]
            hit=name not in blocked and key in cache and (policy=='all' or history.get('load',0)<history.get('compute',0))
            times['policy']+=clock()-t
            path=root/key
            if hit:
                reads,old,checksum=cache[key]
                t=clock()
                ok=not audit or old==digest_value(project(cfg,reads))
                times['audit']+=clock()-t
                if ok:
                    raw=measure('io',path.read_bytes)
                    if measure('hash',lambda:sha256_bytes(raw))!=checksum:
                        raise ValueError('corrupt cache')
                    value=measure('codec',lambda:load_artifact(raw))
                    if not p.contract(value): raise ValueError(name)
                    history['load']=row['load']=clock()-t
                    data[name]=value
                    row['hit']=True
                    continue
                row['alert']=True
                blocked.add(name)
                # The recipe cannot distinguish the two requests. Keep this
                # closure private until the caller supplies a new certified plan.
                quarantine.update(graph.descendants({name}) | {name})
                del cache[key]
            tracked=AccessTrackingDict(cfg) if audit else cfg
            t=clock()
            value=measure('compute',lambda:p.produce(tracked,inputs))
            history['compute']=row['compute']=clock()-t
            if not p.contract(value): raise ValueError(name)
            data[name]=value
            row['blocked']=name in blocked
            if name in blocked or key in cache: continue
            t=clock()
            benefit=future[key]*(history['compute']-history.get('load',0))-history.get('store',0)
            store=policy=='all' or benefit>0
            times['policy']+=clock()-t
            if not store: continue
            t=clock()
            try:
                raw=measure('codec',lambda:dump_artifact(value))
                restored=measure('codec',lambda:load_artifact(raw))
                if not measure('codec',lambda:artifact_equal(value,restored)):
                    blocked.add(name)
                    continue
            except ArtifactRepresentationError:
                blocked.add(name)
                continue
            checksum=measure('hash',lambda:sha256_bytes(raw))
            reads=sorted(tracked.accesses) if audit else []
            old=measure('audit',lambda:digest_value(project(cfg,reads)))
            def persist():
                with path.open('xb') as f:
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())
            measure('io',persist)
            cache[key]=reads,old,checksum
            history['store']=row['store']=clock()-t
            row.update(stored=True,size=len(raw))
        outputs.append(data)
        completions.append(clock()-start)
    times['total']=clock()-start
    times['other']=times['total']-sum(v for k,v in times.items() if k!='total')
    return outputs,dict(times=dict(times),events=events,completions=completions)

