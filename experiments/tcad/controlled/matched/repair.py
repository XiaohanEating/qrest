"""Capture the actual first attempt and subsequent recomputation independently."""
import tempfile
from time import perf_counter
from pathlib import Path
import fixtures as f
import study as s
import factorial

METHODS = dict(recovery=(False,False,False), isolation=(True,False,False),
               audit=(False,True,False), repair=(False,True,True), full=(True,True,True))


def cases():
    for project, org, code, change in factorial.CASES:
        old,new = s.base.configuration_for(dict(project=project,organization=org,code=code,change=change))
        yield '-'.join([project,org,str(code),change]), 'original',old,new,s.base.incomplete_graph(project,org)
    for key, cfg in f.designs():
        for kind in f.SCENARIOS:
            yield key,kind,f.configuration(kind,cfg,0),f.configuration(kind,cfg,1),None


def evaluate(graph,old,new,kind,ref,method):
    _,audit,repair = METHODS[method]
    with tempfile.TemporaryDirectory() as cache:
        executor = s.ObservedExecutor(graph,cache,s.ENV,audit)
        f.GAIN = 1
        cold = executor.execute(s.base.enriched_configuration(graph,old))
        f.GAIN = 2 if kind in ('global','hidden') else 1
        # Intercept the engine boundary without running an extra lookup.
        execute = executor.engine.execute
        attempts = []
        def record(*args,**kwargs):
            result = execute(*args,**kwargs)
            attempts.append(result)
            return result
        executor.engine.execute = record
        start = perf_counter()
        delivered = executor.execute(s.base.enriched_configuration(graph,new),repair_on_alert=repair)
        wall = perf_counter()-start
        first = attempts[0]
        metrics = delivered.metrics
        initial = f.hashes(first.artifacts)
        final = f.hashes(delivered.artifacts)
        statuses = {k:r['status'] for k,r in first.nodes.items()}
        triggered = metrics.get('pre_repair_audit',metrics['observed_audit'])
        score = delivered.artifacts['logical_failure']
        assert len(attempts)==1+metrics['repair_attempts']
        return dict(cold=f.hashes(cold.artifacts),initial=initial,final=final,status=statuses,
                    wrong_hits=[k for k,v in initial.items() if v!=ref[k] and statuses[k]=='reused'],
                    trace=triggered,alert=bool(triggered and any(triggered.values())),
                    after=metrics['observed_audit'],repairs=metrics['repair_attempts'],
                    extra_nodes=sum(v['status']!='reused' for a in attempts[1:] for v in a.nodes.values()),
                    extra_s=metrics['repair_wall_s'],wall_s=wall,audit_s=metrics['observed_audit_s'],
                    errors=score['errors'],shots=score['shots'])


def main():
    root = s.OUT/'repair'
    for i,(key,kind,old,new,original) in enumerate(cases()):
        target = root/kind/(key+'.json')
        if target.exists():
            continue
        f.GAIN = 2 if kind in ('global','hidden') else 1
        if original:
            ast = s.base.audit_graph(original)
            case = dict(project=key.split('-')[0],organization=key.split('-')[1])
            graphs = {b:s.base.execution_graph(case,True,False,b,ast,None,{}) for b in (True,False)}
        else:
            graphs = {b:f.graph(kind,1,b) for b in (True,False)}
        ref = f.reference(graphs[False],new)
        expected = f.hashes(ref)
        methods = list(METHODS)
        k = i % len(methods)
        runs = {m:evaluate(graphs[METHODS[m][0]],old,new,kind,expected,m)
                for m in methods[k:]+methods[:k]}
        score = ref['logical_failure']
        s.write(target,dict(key=key,kind=kind,old=old,new=new,reference=expected,
            errors=score['errors'],shots=score['shots'],runs=runs))
        if i%40==0:
            print(i,kind,flush=True)


if __name__=='__main__':
    main()
