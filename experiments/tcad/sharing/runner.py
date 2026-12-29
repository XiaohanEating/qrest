"""One paired sequence per store. All methods return every stage in request order."""
from workloads import *
from tcad_incremental.partition import project as partition,admit
from tcad_incremental.serialization import artifact_digest, dump_artifact,load_artifact,artifact_equal
from tcad_incremental.baselines.dynamic import AccessTrackingDict
from tcad_incremental.recovery import ConfigurationVisitor
from tcad_incremental.metrics import peak_rss_bytes
import time, inspect, ast, textwrap, tempfile, gc, hashlib
from time import perf_counter as now
from mandala.imports import op, Storage

ENV='pinned-private'
@op
def operation(node,opts,parents,version):
    global ledger
    t=now()
    x={k:load_artifact(v) for k,v in parents.items()}
    ledger['codec']+=now()-t
    t=now()
    a=active.producers[node].produce(opts,x)
    ledger['compute']+=now()-t
    ledger['calls']+=1
    t=now()
    data=dump_artifact(a)
    ledger['codec']+=now()-t
    ledger['writes']+=1
    ledger['payload']+=len(data)
    return data

def scan(g):
    # Audited adapter set: no config escapes, calls to native kernels use
    # already projected values. General Python requires a certificate.
    ps=[]
    for p in g.producers.values():
        f=p.produce
        v=ConfigurationVisitor(*list(inspect.signature(f).parameters)[:2])
        v.visit(ast.parse(textwrap.dedent(inspect.getsource(f))))
        if v.unresolved:raise ValueError(v.unresolved)
        ps.append(replace(p,reads=tuple(sorted(v.coordinates))))
    return DependencyGraph(ps)

def evaluate(wl,method,path):
    global active,ledger
    active=graph(wl['family'])
    seq=wl['requests']
    disk=wl['medium']=='file'
    data=[]
    ledger=Counter()
    cpu=time.process_time()
    start=now()
    def timed(k,f):
        t=now()
        v=f()
        ledger[k]+=now()-t
        return v
    if method in ('qrest','all','count','helix'):
        active=timed('analysis',lambda:scan(active))
    if method=='mandala':
        db=Storage(db_path=str(path/'store.db') if disk else ':memory:')
    elif method!='direct':
        plan=timed('plan',lambda:partition(active,seq,ENV,method if method in ('whole','dataset') else 'stage'))
        left=plan.multiplicity.copy()
    store={}
    lcost={}
    scost={}
    ccost={}
    ancestors={}
    for u in active.topological_order:
        ancestors[u]=set()
        for v in active.producers[u].predecessors:
            ancestors[u].update({v}|ancestors[v])
    for i,c in enumerate(seq):
        out={}
        dur={}
        if method=='mandala':
            handles={}
            with db:
                for u in active.topological_order:
                    p=active.producers[u]
                    opts={k:c[k] for k in p.reads}
                    ref=operation(u,opts,{v:handles[v] for v in p.predecessors},p.implementation)
                    handles[u]=db.load_ref(ref.hid).obj
                    out[u]=timed('codec',lambda:load_artifact(handles[u]))
                    if not p.contract(out[u]):raise ValueError(u)
            data.append(out)
            continue
        for u in active.topological_order:
            p=active.producers[u]
            parents={k:out[k] for k in p.predecessors}
            if method!='direct':
                t=now()
                key=plan.rows[i][u]
                left[key]-=1
                use=key in store and (method!='qrest' or lcost.get(u,0)<ccost[u])
                ledger['policy']+=now()-t
                if use:
                    t=now()
                    raw,reads=store[key]
                    if reads is not None and any(c[k]!=v for k,v in reads.items()):
                        raise ValueError('incorrect projected hit')
                    if disk:
                        encoded=timed('io',raw.read_bytes)
                        value=timed('codec',lambda:load_artifact(encoded))
                    else:
                        value=raw
                    if not p.contract(value):raise ValueError(u)
                    out[u]=value
                    dur[u]=lcost[u]=now()-t
                    if not left[key] and method=='qrest':store.pop(key)
                    continue
            tracked=AccessTrackingDict(c) if method in ('qrest','all','count','helix') else c
            t=now()
            value=p.produce(tracked,parents)
            ccost[u]=dur[u]=now()-t
            ledger['compute']+=dur[u]
            ledger['calls']+=1
            if not p.contract(value):raise ValueError(u)
            out[u]=value
            if method=='direct' or key in store:continue
            t=now()
            if method=='qrest':
                save=admit(left[key],ccost[u],lcost.get(u,0),scost.get(u,0))
            elif method=='helix':
                save=dur[u]+sum(dur[v] for v in ancestors[u])>2*lcost.get(u,0)
            elif method=='dataset':save=u in ('code','circuit','samples')
            elif method=='count':save=left[key]>0
            else:save=True
            ledger['policy']+=now()-t
            if save:
                t=now()
                reads={k:c[k] for k in tracked.accesses} if isinstance(tracked,AccessTrackingDict) else None
                if disk:
                    encoded=timed('codec',lambda:dump_artifact(value))
                    raw=path/str(key)
                    timed('io',lambda:raw.write_bytes(encoded))
                    ledger['payload']+=len(encoded)
                else:raw=value
                store[key]=raw,reads
                ledger['writes']+=1
                scost[u]=now()-t
        data.append(out)
    ledger['wall']=now()-start
    ledger['cpu']=time.process_time()-cpu
    ledger['process_peak']=peak_rss_bytes()
    ledger['disk']=sum(f.stat().st_size for f in path.glob('*') if f.is_file())
    return data,dict(ledger)

def profile(wl):
    g=graph(wl['family'])
    found=scan(g)
    assert closure(g)==closure(found)
    seq=wl['requests']
    plans={k:partition(g,seq,ENV,k) for k in ('whole','stage','dataset')}
    rows=[]
    refs=[]
    for c in seq:
        a={}
        row={}
        for u in g.topological_order:
            p=g.producers[u]
            x={k:a[k] for k in p.predecessors}
            t=now()
            a[u]=p.produce(c,x)
            dt=now()-t
            assert p.contract(a[u])
            row[u]=dict(seconds=dt,bytes=len(dump_artifact(a[u])),id=artifact_digest(a[u]))
        row['qubits']=a['circuit'].num_qubits
        rows.append(row)
        refs.append(a)
    return refs,dict(reference=rows,classes={k:v.rows for k,v in plans.items()})

def block(wl,batch,methods_to_run=methods):
    refs,report=profile(wl)
    order=methods_to_run.copy()
    random.Random(7901+wl['id']+batch*1000).shuffle(order)
    report.update(batch=batch,id=wl['id'],runs={})
    for m in order:
        gc.collect()
        with tempfile.TemporaryDirectory() as temp:
            t=now()
            data,row=evaluate(wl,m,Path(temp))
            row['outer']=now()-t
            row['wrong']=[(i,u) for i,(a,b) in enumerate(zip(refs,data,strict=True)) for u in a if not artifact_equal(a[u],b[u])]
            row['summary']=sum(not artifact_equal(a['logical_failure'],b['logical_failure']) for a,b in zip(refs,data))
            report['runs'][m]=row
            del data
            if m=='mandala':gc.collect()
    return report

if __name__=='__main__':
    for i in [15,27,39]:
        z=block(matrix()[i],0)
        print(i,[(k,round(v['wall'],3),v['calls'],len(v['wrong'])) for k,v in z['runs'].items()],flush=True)

