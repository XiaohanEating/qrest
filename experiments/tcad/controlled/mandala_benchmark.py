"""Mandala-native operation memoization on the Stim workload family."""
from pathlib import Path
import hashlib,json,os,platform,sys,time,tempfile
import numpy as np,stim,pymatching
from mandala.imports import Storage,op
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from tcad_incremental.serialization import dump_artifact, load_artifact
MANIFEST=ROOT/'research/tcad-incremental-2026-12-20/results/phase3/workload-manifest.json'
@op
def make_circuit(distance,rounds,p):
    circuit = stim.Circuit.generated('surface_code:rotated_memory_z',distance=distance,
                                     rounds=rounds,after_clifford_depolarization=p)
    return dump_artifact(circuit)
@op
def make_dem(circuit,decompose):
    # Mandala's native float storage rounds selected DEM probabilities by one
    # ULP. Store the repository's lossless structured artifact bytes so the
    # baseline preserves the scientific object exactly.
    return dump_artifact(circuit.detector_error_model(decompose_errors=decompose))
@op(nout=2)
def sample(circuit,shots,seed):
    d,o=circuit.compile_detector_sampler(seed=seed).sample(shots=shots,separate_observables=True)
    return np.ascontiguousarray(d,dtype=np.uint8),np.ascontiguousarray(o,dtype=np.uint8)
@op
def predict(dem,detectors):
    m=pymatching.Matching.from_detector_error_model(dem)
    return np.asarray([m.decode(row) for row in detectors],dtype=np.uint8)
@op
def failures(observables,predictions):return np.any(observables!=predictions,axis=1).astype(np.uint8)
def resolve(storage,ref):
    if isinstance(ref,tuple): return tuple(resolve(storage,x) for x in ref)
    return storage.load_ref(ref.hid).obj
def sha(x):
    if isinstance(x,(stim.Circuit,stim.DetectorErrorModel)):
        b=dump_artifact(x)
    elif isinstance(x,tuple):b=b''.join(sha(a).encode() for a in x)
    elif isinstance(x,np.ndarray):b=x.tobytes()+str(x.shape).encode()
    else:b=bytes(x)
    return hashlib.sha256(b).hexdigest()
def main(out):
    designs=[x for x in json.loads(MANIFEST.read_text(encoding='utf8'))['designs'] if x['project']=='Stim']
    order=json.loads(MANIFEST.read_text(encoding='utf8'))['orders']['original']
    byid={x['id']:x['configuration'] for x in designs};ids=[x for x in order if x in byid]
    def pure(c):
      circuit=load_artifact(make_circuit.__wrapped__(c['distance'],c['rounds'],c['physical_error_rate']))
      model=load_artifact(make_dem.__wrapped__(circuit,c['decompose_errors']))
      det,obs=sample.__wrapped__(circuit,c['shots'],c['sampler_seed'])
      pred=predict.__wrapped__(model,det); fail=failures.__wrapped__(obs,pred)
      return [sha(z) for z in (circuit,model,det,obs,pred,fail)],int(fail.sum())
    pairs=[]
    for rep in range(7):
      methods=('direct','mandala') if rep%2==0 else ('mandala','direct')
      values={}
      for method in methods:
        start=time.perf_counter()
        if method=='direct':
          rows=[]
          for key in ids:
            v=pure(byid[key]);rows.append(dict(id=key,hashes=v[0],errors=v[1]))
          values[method]=dict(rows=rows,seconds=time.perf_counter()-start,stored_calls=0,cache_info='no persistent storage')
        else:
          rows=[]
          db = str(Path(out).with_name(Path(out).name + f'.{rep}.sqlite'))
          # Each pair starts from an actually empty persistent store. Mandala
          # leaves SQLite sidecar files behind, so remove those as well.
          for suffix in ('', '-wal', '-shm'):
            candidate = Path(db + suffix)
            if candidate.exists():
              candidate.unlink()
          with Storage(db_path=db,deps_path=None) as store:
            with store:
              for key in ids:
                c=byid[key]; r=make_circuit(c['distance'],c['rounds'],c['physical_error_rate']); circuit=load_artifact(resolve(store,r))
                r=make_dem(circuit,c['decompose_errors']);model=load_artifact(resolve(store,r))
                r=sample(circuit,c['shots'],c['sampler_seed']);det,obs=resolve(store,r)
                r=predict(model,det);pred=resolve(store,r);r=failures(obs,pred);fail=resolve(store,r)
                rows.append(dict(id=key,hashes=[sha(z) for z in (circuit,model,det,obs,pred,fail)],errors=int(fail.sum())))
          elapsed=time.perf_counter()-start
          calls=store.conn().execute('SELECT COUNT(DISTINCT call_history_id) FROM calls').fetchone()[0]
          values[method]=dict(rows=rows,seconds=elapsed,stored_calls=calls,
                              cache_info={'in_memory_calls':len(store.calls.cache)})
      equal=[a['hashes']==b['hashes'] and a['errors']==b['errors'] for a,b in zip(values['direct']['rows'],values['mandala']['rows'])]
      pairs.append(dict(repeat=rep,order=list(methods),direct=values['direct'],mandala=values['mandala'],all_artifacts_equal=all(equal),equal_tasks=sum(equal)))
    report=dict(tool='Mandala native @op memoization',source_commit='f9b74695f5add8e3382eb984c1dfca605c7ef106',version='pymandala 0.2.0a0',python=sys.version,platform=platform.platform(),numpy=np.__version__,stim=stim.__version__,pymatching=pymatching.__version__,designs=len(ids),pairs=pairs)
    Path(out+'.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({'designs':len(ids),'pairs':len(pairs),'artifact_equal':all(p['all_artifacts_equal'] for p in pairs),'ratios':[p['mandala']['seconds']/p['direct']['seconds'] for p in pairs]},indent=2))
if __name__=='__main__':
    import tempfile
    path=sys.argv[1]
    main(path)

