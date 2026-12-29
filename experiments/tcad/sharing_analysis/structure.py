"""Factorial stage recovery test. The generator, not the tested analyzer, labels the inputs."""
import hashlib, linecache, sys, json, time, itertools
from pathlib import Path
from dataclasses import replace
from collections import Counter
import stim
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sharing'))
from workloads import root,write,read,Producer,DependencyGraph,certify,project
from tcad_incremental.partition import project as project_stages
from tcad_incremental.serialization import artifact_equal
clock=time.perf_counter
levels=dict(depth=(0,1,3),density=(1,3),branch=(0,1),alias=(0,1),state=('input','global','closure'),
            locality=('single','both'),changes=(1,2),topology=('fork','chain'),opaque=(0,1))
class Gate:
    def value(self):return .0004

def generated(d):
    n=d['density']
    base='a' if d['alias'] else 'c'
    terms=[f"{base}['p{i}']" for i in range(n)]
    known={f'p{i}' for i in range(n)}
    if d['branch']:
        terms[0]=f"({terms[0]} if {base}['switch'] else {base}['alt'])"
        known.update(['switch','alt'])
    if d['state']=='input':
        known.add('offset')
        terms.append(f"{base}['offset']")
    else:terms.append('offset')
    if d['opaque']:terms.append('gate.value()')
    lines=['def leaf(c):']
    if d['alias']:lines.append('    a=c')
    lines.append('    return '+'+'.join(terms))
    name='leaf'
    for depth in range(d['depth']):
        lines+=['def step'+str(depth)+'(c):','    return '+name+'(c)']
        name='step'+str(depth)
    if d['depth']==0:lines[0]='def entry(c,x):'
    else:
        lines+=['def entry(c,x):','    return '+('leaf' if d['depth']==1 else 'step'+str(d['depth']-2))+'(c)']
    if d['state']=='closure':
        lines=['def make(offset):']+['    '+l for l in lines]+['    return entry','entry=make(0.0003)']
    src='\n'.join(lines)+'\n'
    label='<generated_'+hashlib.sha256(src.encode()).hexdigest()+'>'
    linecache.cache[label]=(len(src),None,src.splitlines(True),label)
    ns={'offset':.0003,'gate':Gate(),'__name__':'generated'}
    exec(compile(src,label,'exec'),ns)
    return ns['entry'],known

def inputs(d):
    a=dict(p0=.001,p1=.002,p2=.003,alt=.004,switch=False,offset=.0003,extra=0,aux=.002)
    b=dict(a,extra=1)
    c=dict(b,switch=True) if d['branch'] else dict(b,p0=.005)
    if d['changes']==2:c.update(aux=.003)
    return [a,b,c,dict(c,p0=.006),dict(a),dict(a,aux=.003)]

def plain(c,x):return c['aux']
def circuit(c,x):
    p=sum(x.values())
    z=stim.Circuit()
    z.append('X_ERROR',[0],[p])
    return z

def build(d):
    f,truth=generated(d)
    b=f if d['locality']=='both' else plain
    p=('rate',) if d['topology']=='chain' else ()
    def join(c,x):return b(c,x)+x['rate']
    # In chain mode an explicit adder joins two rates; the fork has separate circuits.
    stages=[Producer('rate',f),Producer('side',b)]
    if p:
        stages.append(Producer('joint',circuit,predecessors=('rate','side')))
        stages.append(Producer('copy',lambda c,x:x['joint'].copy(),predecessors=('joint',)))
    else:
        stages.extend([Producer('left',circuit,predecessors=('rate',)),Producer('right',circuit,predecessors=('side',))])
    return stages,[truth,truth if b==f else {'aux'}]

def analyze(d,method):
    stages,truth=build(d)
    configs=inputs(d)
    keys=[]
    probes=0
    start=clock()
    for p,required in zip(stages[:2],truth):
        if method=='static':node=certify(p)
        elif method=='explicit':node=replace(p,reads=tuple(sorted(required)))
        elif method=='probe':
            # Single-coordinate interventions at the first request.
            old=configs[0]
            ref=p.produce(old,{})
            inferred=[]
            for k,x in old.items():
                changed=not x if type(x)==bool else x+.0001
                if p.produce(dict(old,**{k:changed}),{})!=ref:inferred.append(k)
            probes+=len(old)+1
            node=replace(p,reads=tuple(inferred))
        else:node=p
        keys.append(node)
    graph=DependencyGraph(keys+stages[2:])
    setup=clock()-start
    ref_graph=DependencyGraph([replace(p,reads=tuple(sorted(k))) for p,k in zip(stages,truth)]+stages[2:])
    ground=project_stages(ref_graph,configs,'fixed').rows
    t=clock()
    plan=project_stages(graph,configs,'fixed','direct' if method=='direct' else 'stage')
    memo={}
    done=[]
    ledger=[]
    for i,c in enumerate(configs):
        values={}
        for u in graph.topological_order:
            key=plan.rows[i][u]
            if key in memo:
                val,j=memo[key]
                ledger.append((i,u,ground[i][u]==ground[j][u]))
            else:
                p=graph.producers[u]
                val=p.produce(c,{k:values[k] for k in p.predecessors})
                memo[key]=val,i
            values[u]=val
        done.append(values)
    elapsed=clock()-t+setup
    wrong=0
    for c,vals in zip(configs,done):
        refs={}
        for u in ref_graph.topological_order:
            p=ref_graph.producers[u]
            refs[u]=p.produce(c,{k:refs[k] for k in p.predecessors})
            wrong+=int(not artifact_equal(refs[u],vals[u]))
    valid=sum(ok for i,u,ok in ledger)
    opportunities=len(configs)*len(stages)-len(set(k for row in ground for k in row.values()))
    return dict(hits=len(ledger),valid=valid,opportunities=opportunities,probes=probes,wrong=wrong,
        isolated=len(graph.conservative_closure),analysis=setup,elapsed=elapsed,
        calls=len(memo),avoidable=opportunities-valid)
if __name__=='__main__':
    dims=[dict(zip(levels,c)) for c in itertools.product(*levels.values())]
    target=root/'structure-grid.json'
    manifest=dict(dimensions=levels,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),size=len(dims))
    write(root/'structure-lock.json',manifest)
    rows=[]
    names=['direct','explicit','probe','static']
    for i,d in enumerate(dims):
        order=names[i%4:]+names[:i%4]
        z={k:analyze(d,k) for k in order}
        assert z['static']['wrong']==z['explicit']['wrong']==0 and z['static']['hits']==z['static']['valid']
        rows.append(dict(d=d,results=z))
    write(target,rows)
    print(len(rows))
    for k in names:print(k,sum((Counter(r['results'][k]) for r in rows),Counter()))

