"""Surface-code suppression and plan-length study in isolated serial workers."""
from collections import OrderedDict, Counter
from itertools import product
from pathlib import Path
from time import perf_counter as now, process_time
import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import traceback
from importlib.metadata import version
import numpy as np
import pymatching as pm
import stim
from tcad_incremental.evidence import Producer, DependencyGraph
from tcad_incremental.partition import project
from tcad_incremental.metrics import peak_rss_bytes

BASE=Path(__file__).resolve().parents[3]
RESEARCH=BASE/'research/tcad-incremental-2026-12-20'
ROOT=RESEARCH/'results/scalability'
HERE=Path(__file__).resolve()
D=(3,5,7,9,11)
W=1024
MIB=2**20
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':')),encoding='utf8')
    tmp.replace(path)
def plan():
    entries={}
    for n,ps,streams,priors in [(10,1,1,2),(100,2,2,5),(1000,5,4,10),(10000,10,10,20)]:
        for order in ('grid','random'):
            seq=[dict(d=d,p=p,prior=k,seed=100000+d*1000+p*10+s,shots=W)
                 for d,p,s,k in product(D,range(5,5+ps),range(streams),range(11,11+priors))]
            if order=='random':random.Random(8803+n).shuffle(seq)
            assert len(seq)==n==len({tuple(c.values()) for c in seq})
            entries[f'{n}-{order}']={'requests':seq,'methods':['direct','dataset','qrest','capped']}
    seq=[dict(d=d,p=p,prior=k,seed=250000+d*1000+p*10+s,shots=65536)
         for d,p,s,k in product(D,(20,30,40,60),range(4),(15,20,25))]
    entries['suppression']={'requests':seq,'methods':['direct','dataset','qrest']}
    return entries
def circuit(d,p):
    return stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=d,
        after_clifford_depolarization=p,before_round_data_depolarization=p,
        before_measure_flip_probability=p,after_reset_flip_probability=p)
def physical(c,x):return circuit(c['d'],c['p']/10000)
def dem(c,x):return circuit(c['d'],c['p']*c['prior']/200000).detector_error_model(decompose_errors=True)
def matcher(c,x):return pm.Matching.from_detector_error_model(x['dem'])
def samples(c,x):
    return x['circuit'].compile_detector_sampler(seed=c['seed']).sample(
        c['shots'],separate_observables=True,bit_packed=True)
def predictions(c,x):
    return x['matcher'].decode_batch(x['samples'][0],bit_packed_shots=True,bit_packed_predictions=True)
def summary(c,x):
    f=np.ravel(x['predictions']!=x['samples'][1])
    return f,int(np.count_nonzero(f))
def graph():
    return DependencyGraph([Producer('circuit',physical,reads=('d','p')),
        Producer('dem',dem,reads=('d','p','prior')),
        Producer('matcher',matcher,predecessors=('dem',)),
        Producer('samples',samples,reads=('seed','shots'),predecessors=('circuit',),stochastic=True),
        Producer('predictions',predictions,predecessors=('samples','matcher')),
        Producer('summary',summary,predecessors=('samples','predictions'))])
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        assert a.flags.c_contiguous
        h.update(str((a.shape,str(a.dtype))).encode())
        h.update(memoryview(a))
    return h.hexdigest()
def run(requests,method):
    g=graph()
    retained=OrderedDict()
    wcache=Counter()
    hits,calls,evict,comp=Counter(),Counter(),Counter(),Counter()
    peak=resident=0
    verify_time=verify_cpu=0.
    rows=[]
    t0=now()
    cpu0=process_time()
    start=now()
    part=project(g,requests,'bitpacked-stim1.16') if method!='direct' else None
    left=part.multiplicity.copy() if part else None
    plan_s=now()-start
    for i,request in enumerate(requests):
        out={}
        for u in g.topological_order:
            p=g.producers[u]
            if not part:
                key=None
            else:
                key=part.rows[i][u]
                left[key]-=1
                if key in retained:
                    out[u]=retained[key]
                    hits[u]+=1
                    retained.move_to_end(key)
                    if left[key]==0:
                        retained.pop(key)
                        if u=='samples':resident-=wcache.pop(key)
                    continue
            start=now()
            out[u]=value=p.produce(request,{v:out[v] for v in p.predecessors})
            comp[u]+=now()-start
            calls[u]+=1
            may_retain=method in ('qrest','capped') or (method=='dataset' and u in ('circuit','samples'))
            if key is not None and left[key] and may_retain:
                if u=='samples':
                    size=sum(a.nbytes for a in value)
                    if method=='capped':
                        if size>8*MIB:continue
                        while resident+size>8*MIB:
                            old=next(k for k in retained if k in wcache)
                            resident-=wcache.pop(old)
                            retained.pop(old)
                            evict[u]+=1
                    resident+=size
                    wcache[key]=size
                    peak=max(peak,resident)
                retained[key]=value
        f,errors=out['summary']
        vs=now()
        vc=process_time()
        record=[errors,digest(*out['samples']),digest(out['predictions']),digest(f)]
        verify_time+=now()-vs
        verify_cpu+=process_time()-vc
        rows.append(record)
    assert not retained and not wcache and resident==0
    wall=now()-t0
    cpu=process_time()-cpu0
    return dict(seconds=wall-verify_time,outer=wall,cpu=cpu-verify_cpu,verify_s=verify_time,
        plan_s=plan_s,compute_s=comp,calls=calls,hits=hits,
        sample_peak=peak,rss_peak=peak_rss_bytes(),evictions=evict,rows=rows)

def freeze():
    src=[HERE,RESEARCH/'scalability/protocol.md',
         *(BASE/'src/tcad_incremental').rglob('*.py')]
    return dict(rows=plan(),env={k:version(k) for k in ('stim','pymatching','numpy','scipy','psutil')},
        python=platform.python_version(),windows=platform.platform(),
        settings={k:os.environ.get(k) for k in ('PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
        source={p.relative_to(BASE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in src})
def main(args):
    lock=ROOT/'manifest.json'
    if not lock.exists():save(lock,freeze())
    spec=read(lock)
    assert spec==freeze()
    if args.worker:
        cell,method=args.worker
        data=run(spec['rows'][cell]['requests'],method)
        save(ROOT/'runs'/f'{cell}-{method}.json',data)
        print(cell,method,round(data['seconds'],3),sum(data['calls'].values()),flush=True)
        return
    cells=list(spec['rows'])
    cells=['suppression']+cells[:-1]
    for cell in cells:
        ms=spec['rows'][cell]['methods'].copy()
        random.Random(cell+'-2177').shuffle(ms)
        for m in ms:
            label=f'{cell}-{m}.json'
            if (ROOT/'runs'/label).exists():continue
            try:
                subprocess.run([sys.executable,'-u',str(HERE),'--worker',cell,m],check=True)
            except subprocess.CalledProcessError:
                save(ROOT/'exceptions'/label,dict(trace=traceback.format_exc()))
        base=read(ROOT/'runs'/f'{cell}-direct.json')['rows']
        for m in ms:
            current=read(ROOT/'runs'/f'{cell}-{m}.json')['rows']
            wrong=[i for i,(a,b) in enumerate(zip(base,current,strict=True)) if a!=b]
            if wrong:
                save(ROOT/'exceptions'/f'{cell}-{m}-compare.json',wrong)
                raise ValueError((cell,m,wrong[:10]))
    assert freeze()==spec
    print('all staged outputs agreed',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',nargs=2)
    main(parser.parse_args())
