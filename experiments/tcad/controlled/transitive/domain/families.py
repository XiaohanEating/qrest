"""All legal QUITS structures, three batch sizes, cold + requested replay."""
import tempfile
from time import perf_counter
import study as s
import fixtures as f
from tcad_incremental.workflows.quits_memory import make_quits_memory_graph


def design_grid():
    seen=set()
    for d in s.read(s.MANIFEST)['designs']:
        if d['project']!='Quits':
            continue
        cfg=d['configuration'].copy()
        del cfg['shots']
        key=tuple(sorted(cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        for n in (64,256,1024):
            yield dict(cfg,shots=n)


def execute(graph,cfg,method):
    with tempfile.TemporaryDirectory() as temp:
        start=perf_counter()
        if method=='cached':
            engine=s.ObservedExecutor(graph,temp,s.ENV)
        else:
            engine=s.base.DirectNativeExecutor(graph,s.ENV)
        first=engine.execute(cfg)
        middle=perf_counter()
        second=engine.execute(cfg)
        stop=perf_counter()
        return dict(first=f.hashes(first.artifacts),second=f.hashes(second.artifacts),
                    cold=middle-start,revisit=stop-middle,total=stop-start,
                    hits=sum(v['status']=='reused' for v in second.nodes.values()) if method=='cached' else 0)


if __name__=='__main__':
    graph=make_quits_memory_graph()
    for rep in range(3):
        for i,cfg in enumerate(design_grid()):
            target=s.OUT/'families'/str(rep)/f'{i}.json'
            if target.exists():
                continue
            methods=['direct','cached']
            if (i+rep)%2:
                methods.reverse()
            runs={m:execute(graph,cfg,m) for m in methods}
            s.write(target,dict(cfg=cfg,rep=rep,runs=runs))
            if i%20==0:
                print(rep,i,cfg['code'],flush=True)
