"""Identical five-stage tasks. Mandala receives lossless bytes on each edge."""
import tempfile
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import traceback
import sys
import fixtures as f
import study as s
from mandala.imports import op,Storage
from mandala.deps.tracers import DecTracer
from tcad_incremental.serialization import dump_artifact,load_artifact
from tcad_incremental.workflows import stim_memory as w

GAIN = 1


@op
def circuit(distance,rounds,noise,implementation,snapshot):
    p = noise
    if implementation=='ambient':
        p *= GAIN
    if implementation=='altered':
        p *= 2
    cfg = dict(distance=distance,rounds=rounds,physical_error_rate=p)
    return dump_artifact(w.build_circuit(cfg,{}))


@op
def dem(c,decompose):
    return dump_artifact(w.build_dem(dict(decompose_errors=decompose),dict(circuit=load_artifact(c))))


@op
def samples(c,shots,seed):
    return dump_artifact(w.sample_circuit(dict(shots=shots,sampler_seed=seed),dict(circuit=load_artifact(c))))


@op
def predictions(d,x,options):
    inputs = dict(dem=load_artifact(d),samples=load_artifact(x))
    fn = f.indirect if options else w.decode_samples
    return dump_artifact(fn(options,inputs))


@op
def summary(x,y):
    return dump_artifact(w.summarize_logical_failures({},dict(samples=load_artifact(x),predictions=load_artifact(y))))


def native(db,cfg,kind,impl):
    def resolve(ref):
        return db.load_ref(ref.hid).obj
    if impl=='native_revision':
        c = resolve(revision(cfg['distance'],cfg['rounds'],cfg['physical_error_rate']))
    else:
        c = resolve(circuit(cfg['distance'],cfg['rounds'],cfg['physical_error_rate'],impl,
                        GAIN if kind=='snapshot' else 0))
    d = resolve(dem(c,cfg['decompose_errors']))
    x = resolve(samples(c,cfg['shots'],cfg['sampler_seed']))
    y = resolve(predictions(d,x,dict(decoder_mode=cfg['decoder_mode']) if 'decoder_mode' in cfg else {}))
    z = resolve(summary(x,y))
    return {key:load_artifact(v) for key,v in zip(
        ('circuit','dem','samples','predictions','logical_failure'),(c,d,x,y,z))}


def install_revision(phase):
    global revision
    if phase==0:
        @op
        def revision(distance,rounds,noise):
            cfg = dict(distance=distance,rounds=rounds,physical_error_rate=noise)
            return dump_artifact(w.build_circuit(cfg,{}))
    else:
        @op
        def revision(distance,rounds,noise):
            cfg = dict(distance=distance,rounds=rounds,physical_error_rate=noise*2)
            return dump_artifact(w.build_circuit(cfg,{}))


def run(method,kind,items,folder):
    global GAIN
    rows = []
    tracked = method=='tracked'
    with nullcontext(tempfile.mkdtemp(dir=folder,prefix=method+'-')) as tmp:
        start = perf_counter()
        if method in ('mandala','tracked'):
            db = Storage(db_path=str(Path(tmp)/'calls.sqlite'),
                         **(dict(deps_path='__main__',tracer_impl=DecTracer) if tracked else {}))
        for phase in range(1 if kind=='original' else 2):
            GAIN = f.GAIN = 1+phase if kind in ('global','snapshot') else 1
            if tracked and kind=='version':
                install_revision(phase)
                if phase:
                    db.sync_component(component=revision,is_semantic_change=True)
            if method=='ours':
                graph = f.graph(kind,phase)
                executor = s.ObservedExecutor(graph,tmp,s.ENV)
            if method=='direct':
                graph = f.graph(kind,phase)
            if method in ('mandala','tracked'):
                db.__enter__()
            try:
                for key,original in items:
                    cfg = f.configuration(kind,original,phase)
                    attempts = 0
                    if method=='direct':
                        artifacts = f.reference(graph,cfg)
                    elif method=='ours':
                        result = executor.execute(s.base.enriched_configuration(graph,cfg),repair_on_alert=True)
                        attempts = result.metrics['repair_attempts']
                        artifacts = result.artifacts
                    else:
                        impl = 'ambient' if kind in ('global','snapshot') else (
                            'altered' if kind=='version' and phase else 'build_circuit')
                        if tracked and kind=='version':
                            impl = 'native_revision'
                        artifacts = native(db,cfg,kind,impl)
                    score = artifacts['logical_failure']
                    rows.append(dict(key=key,phase=phase,hashes=f.hashes(artifacts),repairs=attempts,
                                     errors=score['errors'],shots=score['shots']))
            finally:
                if method in ('mandala','tracked'):
                    db.__exit__(*sys.exc_info())
        seconds = perf_counter()-start
        return dict(folder=Path(tmp).name,rows=rows,seconds=seconds,bytes=sum(x.stat().st_size for x in Path(tmp).rglob('*') if x.is_file()))


def main(smoke=False):
    root = s.OUT/'tools'
    root.mkdir(exist_ok=True,parents=True)
    items = f.designs()
    if smoke:
        items = items[:1]
    for i,kind in enumerate(['original']*(1 if smoke else 7)+['explicit','helper','global','snapshot','version']):
        output = root/f'{i}-{kind}.json'
        if not smoke and output.exists():
            continue
        order = ['ours','mandala']
        if i%2:
            order.reverse()
        if kind in ('global','version'):
            order.append('tracked')
        ref = run('direct',kind,items,root)
        results = {}
        for method in order:
            try:
                value = run(method,kind,items,root)
            except Exception:
                if method!='tracked':
                    raise
                results[method] = dict(unavailable=traceback.format_exc())
                print(results[method]['unavailable'][-650:])
                continue
            for a,b in zip(value['rows'],ref['rows'],strict=True):
                assert (a['key'],a['phase'])==(b['key'],b['phase'])
                a['different'] = [k for k,h in b['hashes'].items() if a['hashes'][k]!=h]
            results[method] = value
            print(i,kind,method,sum(bool(r['different']) for r in value['rows']),flush=True)
        if not smoke:
            s.write(output,dict(kind=kind,order=order,reference=ref,results=results))


if __name__=='__main__':
    main('--smoke' in sys.argv)

