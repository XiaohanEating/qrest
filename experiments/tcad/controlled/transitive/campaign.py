"""Independent databases per transition. Each method includes cold fill and changed request."""
import sys
import tempfile
from pathlib import Path
from time import perf_counter as now
from unittest.mock import patch
import study as s
import fixtures as f
import repair
import adapter
import recover
from mandala.imports import op, Storage, track
from mandala.deps.tracers import DecTracer

GAIN = 1


@track
def multiplier():
    return GAIN


@op
def stage(name,options,parents,implementation,source):
    factor = None
    if source=='global':
        factor = GAIN
    if source=='hidden':
        factor = multiplier()
    return adapter.produce(name,options,parents,factor)


def native(db,cfg,kind):
    values,fields = {},{}
    adapter.calls.clear()
    with db:
        for name in adapter.graph.topological_order:
            p = adapter.graph.producers[name]
            args = adapter.arguments(name,cfg)
            fields[name] = sorted(args)
            source = kind if name=='circuit' and kind in ('global','hidden') else ''
            handle = stage(name,args,{k:values[k] for k in p.predecessors},p.implementation,source)
            values[name] = db.load_ref(handle.hid).obj
    return {k:adapter.load_artifact(v) for k,v in values.items()},dict(fields=fields,calls=adapter.calls.copy())


def set_state(kind,phase,holdout,path):
    global GAIN
    GAIN = f.GAIN = 1+phase if kind in ('global','hidden') else 1
    if holdout:
        import unseen
        unseen.change(kind,phase,path)


def graph_for(kind,original):
    return s.base.audit_graph(original).graph if original else f.graph(kind,1)


def pair(spec,method,folder,holdout):
    key,kind,old,new,original = spec
    tracked = method=='mandala'
    rows = []
    db = None
    for phase,cfg in enumerate([old,new]):
        set_state(kind,phase,holdout,folder.parent/'state.txt')
        confirmations = []
        start = now()
        if tracked:
            if not phase:
                db = Storage(db_path=str(folder/'calls.sqlite'),deps_path='__main__',tracer_impl=DecTracer)
            with patch('builtins.input',side_effect=lambda *a:confirmations.append('y') or 'y'):
                artifacts,row = native(db,cfg,kind)
            row.update(confirmations=len(confirmations))
        else:
            graph = graph_for(kind,original)
            state = {}
            if method!='current':
                graph,state = recover.recover(graph,method!='recover')
            enriched = s.base.enriched_configuration(graph,cfg)
            analysis = now()-start
            audit = method in ('current','full')
            exe = s.ObservedExecutor(graph,folder,s.ENV,audit)
            attempts = []
            run = exe.engine.execute
            def record(*a,**kw):
                result = run(*a,**kw)
                attempts.append(result)
                return result
            exe.engine.execute = record
            result = exe.execute(enriched,repair_on_alert=audit)
            artifacts = result.artifacts
            elapsed = now()-start
            calls = [[n for n,v in a.nodes.items() if v['status']!='reused'] for a in attempts]
            row = dict(analysis=analysis,calls=calls[0],extra=sum(map(len,calls[1:])),
                       repairs=len(calls)-1,state=state,reads={n:list(p.reads) for n,p in graph.producers.items()},
                       unknown={n:[u.reason for u in p.unresolved_accesses] for n,p in graph.producers.items()},
                       initial=f.hashes(attempts[0].artifacts))
        row.update(seconds=now()-start if tracked else elapsed,hashes=f.hashes(artifacts),
                   errors=artifacts['logical_failure']['errors'],shots=artifacts['logical_failure']['shots'],
                   size=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()))
        rows.append(row)
    return rows


def run(spec,i,holdout,smoke):
    key,kind,old,new,original = spec
    output = s.OUT/('holdout' if holdout else 'regression')/kind/(key+'.json')
    if not smoke and output.exists():
        return
    from contextlib import nullcontext
    base = s.OUT/('pilot' if smoke else 'stores')
    base.mkdir(exist_ok=True)
    with nullcontext(tempfile.mkdtemp(dir=base,prefix=str(i)+'-')) as tmp:
        directory = Path(tmp)
        adapter.graph = graph_for(kind,original)
        refs = []
        for phase,cfg in enumerate([old,new]):
            set_state(kind,phase,holdout,directory/'state.txt')
            a = f.reference(adapter.graph,cfg)
            refs.append(dict(hashes=f.hashes(a),errors=a['logical_failure']['errors'],shots=a['logical_failure']['shots']))
        methods = ['current','recover','isolate','full']
        if not holdout:
            methods.append('mandala')
        k = i%len(methods)
        runs = {}
        for method in methods[k:]+methods[:k]:
            folder = directory/method
            folder.mkdir()
            runs[method] = pair(spec,method,folder,holdout)
        if not holdout:
            previous = s.read(s.ROOT/'results/matched-p0/repair'/kind/(key+'.json'))
            historical = dict(input_match=(old==previous['old'] and new==previous['new']),
                              reference_match=refs[-1]['hashes']==previous['reference'],
                              current_match=runs['current'][-1]['hashes']==previous['runs']['full']['final'])
            assert historical['input_match']
        else:
            historical = None
        print(i,kind,[m for m,v in runs.items() if v[-1]['hashes']!=refs[-1]['hashes']],flush=True)
        if not smoke:
            s.write(output,dict(folder=directory.name,key=key,kind=kind,old=old,new=new,refs=refs,runs=runs,historical=historical))


if __name__=='__main__':
    smoke = '--smoke' in sys.argv
    if smoke:
        for i,spec in enumerate(repair.cases()):
            if i>=16:
                break
            run(spec,i,False,True)
    else:
        import unseen
        here = Path(__file__).resolve().parent
        lock = s.freeze(Path(__file__).resolve())
        for p in [*here.glob('*.py'),here/'design.md',*list((here.parent/'matched').glob('*.py')),here.parent/'factorial.py']:
            lock['sha256'][p.relative_to(s.PROJECT).as_posix()] = s.digest(p)
        for row in s.read(s.OUT/'holdout-lock.json'):
            assert s.digest(Path(row['Path']))==row['Hash'].lower()
        target = s.OUT/'lock.json'
        if not target.exists():
            s.write(target,lock)
        assert lock==s.read(target)
        if len(sys.argv)==1:
            import subprocess
            jobs = []
            for slot in range(8):
                log = (s.OUT/f"worker-{slot}.log").open("a",encoding="utf8")
                jobs.append(subprocess.Popen([sys.executable,__file__,str(slot)],stdout=log,stderr=subprocess.STDOUT))
            codes = [p.wait() for p in jobs]
            print(codes)
            sys.exit(int(any(codes)))
        for holdout,items in [(False,repair.cases()),(True,unseen.cases())]:
            for i,spec in enumerate(items):
                if i%8==int(sys.argv[1]):
                    run(spec,i,holdout,False)
        assert all(s.digest(s.PROJECT/k)==v for k,v in lock['sha256'].items())


