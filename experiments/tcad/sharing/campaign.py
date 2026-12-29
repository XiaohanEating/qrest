"""Each worker owns disjoint pairs. A new process starts each execution batch."""
from workloads import *
import hashlib, time, traceback, platform, subprocess
from importlib.metadata import version
from concurrent.futures import ThreadPoolExecutor

def freeze():
    source=[*here.glob('*.py'),*(project/'src/tcad_incremental').rglob('*.py'),base/'sharing/protocol.md',base/'results/phase3/workload-manifest.json']
    return dict(rows=matrix(),methods=methods,batches=3,workers=6,python=platform.python_version(),
        env={k:version(k) for k in ('pymandala','quits','numpy','stim','pymatching','ldpc')},
        settings={k:os.environ.get(k) for k in ('PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
        source={p.relative_to(project).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source})

def main():
    lock=root/'manifest.json'
    if not lock.exists():write(lock,freeze())
    spec=read(lock)
    assert spec==freeze()
    if len(sys.argv)>1:
        from runner import block
        batch,slot=map(int,sys.argv[1:])
        rows=spec['rows'].copy()
        random.Random(820+batch).shuffle(rows)
        for w in rows[slot::spec['workers']]:
            target=root/'runs'/f"{batch}-{w['id']:03}.json"
            if target.exists():continue
            print(batch,w['id'],w['family'],w['mode'],w['medium'],flush=True)
            start=time.perf_counter()
            try:
                z=block(w,batch)
                z['duration']=time.perf_counter()-start
                write(target,z)
            except Exception:
                traceback.print_exc()
                write(root/'exceptions'/target.name,dict(batch=batch,id=w['id'],trace=traceback.format_exc()))
        return
    def worker(k):
        with (root/f'batch{batch}-slot{k}.log').open('a',encoding='utf8') as log:
            return subprocess.call([sys.executable,'-u',__file__,str(batch),str(k)],stdout=log,stderr=subprocess.STDOUT)
    for batch in range(3):
        with ThreadPoolExecutor(spec['workers']) as pool:
            print(batch,list(pool.map(worker,range(spec['workers']))),flush=True)
    assert spec==freeze()
    print('records',len(list((root/'runs').glob('*.json'))))
if __name__=='__main__':main()
