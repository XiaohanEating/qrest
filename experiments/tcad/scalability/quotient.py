"""Exact certificates for the joint detector-and-logical distribution of a Stim DEM."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
import hashlib
import json
from pathlib import Path
from random import Random
from time import perf_counter
import numpy as np
import pymatching as pm
import stim

def fault_masks(dem):
    # Stim expands repeat/shift semantics. Separators annotate a single error.
    detector_count=dem.num_detectors
    for op in dem.flattened():
        if op.type in ('detector','logical_observable'):
            continue
        if op.type!='error':raise ValueError(op.type)
        p=Fraction(op.args_copy()[0])
        if not 0<=p<Fraction(1,2):
            raise ValueError('The positive Fourier factor condition requires p < 1/2')
        mask=0
        for t in op.targets_copy():
            if t.is_separator():continue
            if t.is_relative_detector_id():i=t.val
            elif t.is_logical_observable_id():i=detector_count+t.val
            else:raise ValueError(t)
            mask ^= 1<<i
        if mask and p:yield mask,p

def signature(dem):
    grouped=defaultdict(lambda:Fraction(1))
    for mask,p in fault_masks(dem):grouped[mask]*=1-2*p
    return dem.num_detectors,dem.num_observables,tuple(sorted(grouped.items()))

def parity_witness(a,b):
    """Find a parity separating two unequal exact signatures in sparse time."""
    if a[:2]!=b[:2]:raise ValueError('The observation frames must agree')
    first,second=dict(a[2]),dict(b[2])
    diff={v:first.get(v,Fraction(1))/second.get(v,Fraction(1)) for v in first.keys()|second.keys()
        if first.get(v,Fraction(1))!=second.get(v,Fraction(1))}
    if not diff:return None
    constant=Fraction(1)
    for r in diff.values():constant*=r
    remaining=list(diff)+( [0] if constant!=1 else [] )
    support_size=len(remaining)
    bits=[]
    while len(remaining)>1:
        xor=remaining[0]^remaining[1]
        bit=xor & -xor
        lo=[v for v in remaining if not v&bit]
        hi=[v for v in remaining if v&bit]
        assert lo and hi
        remaining=lo if len(lo)<=len(hi) else hi
        bits.append(bit)
    for number,values in enumerate(product((0,1),repeat=len(bits)),1):
        t=sum(bit for bit,val in zip(bits,values) if val)
        witness=Fraction(1)
        for v,ratio in diff.items():
            if (t&v).bit_count()%2:witness*=ratio
        if witness!=1:
            return dict(parity=t,tested=number,support_size=support_size)
    raise AssertionError('A nonzero coefficient survived projection')

def exhaustive_law(dem):
    """Separate oracle enumerating the complete law for small frames."""
    size=2**(dem.num_detectors+dem.num_observables)
    masses=[Fraction(i==0) for i in range(size)]
    for v,p in fault_masks(dem):
        masses=[(1-p)*masses[x]+p*masses[x^v] for x in range(size)]
    return tuple(masses)

def small():
    rng=Random(6701)
    merged=0
    for i in range(1024):
        entries=[rng.randrange(1,16) for _ in range(5)]
        def build(rows):
            model=stim.DetectorErrorModel('detector D2\nlogical_observable L0')
            for v,p in rows:
                ts=[stim.target_relative_detector_id(j) for j in range(3) if v>>j&1]
                if v>>3&1:ts.append(stim.target_logical_observable_id(0))
                model.append('error',p,ts)
            return model
        raw=[(v,p) for v,p in zip(entries,[.125,.0625,.25,.03125,.375])]
        regroup=[(v,float((1-q)/2)) for v,q in signature(build(raw))[2]]
        rng.shuffle(regroup)
        unrelated=raw+[(v,.0078125) for v in rng.sample(range(1,16),1+i%9)]
        a,b,c=map(build,(raw,regroup,unrelated))
        for x,y in ((a,b),(a,c),(b,c)):
            sx,sy=signature(x),signature(y)
            lx,ly=exhaustive_law(x),exhaustive_law(y)
            assert (sx==sy)==(lx==ly)
            witness=parity_witness(sx,sy)
            assert (witness is None)==(lx==ly)
            if witness:
                t=witness['parity']
                assert 0<witness['tested']<=witness['support_size']
                assert sum(u for j,u in enumerate(lx) if (j&t).bit_count()%2)!=sum(
                    u for j,u in enumerate(ly) if (j&t).bit_count()%2)
        assert signature(a)==signature(b)!=signature(c)
        merged+=a!=b
    return merged

def surface():
    rows=[]
    changed=0
    for d,p in product((3,5,7,9,11),(.0005,.0014,.002,.003,.004,.006)):
        c=stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=d,
            after_clifford_depolarization=p,before_round_data_depolarization=p,
            before_measure_flip_probability=p,after_reset_flip_probability=p)
        a=c.detector_error_model(decompose_errors=True)
        undecomposed=c.detector_error_model(decompose_errors=False)
        flat=a.flattened()
        fault=[y for y in flat if y.type=='error']
        others=[y for y in flat if y.type!='error']
        b=stim.DetectorErrorModel()
        for row in reversed(fault):b.append(row)
        for row in others:b.append(row)
        t=perf_counter()
        s=signature(a)
        dt=perf_counter()-t
        assert signature(b)==s and a!=b
        same=signature(undecomposed)==s
        syn,_=c.compile_detector_sampler(seed=716).sample(1024,bit_packed=True,separate_observables=True)
        maps=[pm.Matching.from_detector_error_model(v) for v in [a,undecomposed]]
        predictions=[m.decode_batch(syn,bit_packed_shots=True) for m in maps]
        dchanged=int(np.count_nonzero(np.any(predictions[0]!=predictions[1],axis=1)))
        da,la,_=a.compile_sampler(seed=303).sample(128,bit_packed=True)
        db,lb,_=b.compile_sampler(seed=303).sample(128,bit_packed=True)
        difference=int(np.count_nonzero(np.any(da!=db,axis=1)|np.any(la!=lb,axis=1)))
        changed+=difference>0
        rows.append(dict(d=d,p=p,detectors=a.num_detectors,observables=a.num_observables,
            flattened_errors=len(fault),masks=len(s[2]),seconds=dt,
            seeded_rows_changed=difference, decomp_same=same, decomp_native_equal=a==undecomposed,
            matcher_edges=[m.num_edges for m in maps], decomp_prediction_diff=dchanged))
    return rows,changed

def content():
    """Count offline parent-content classes on the earlier complete-output dataset."""
    root=Path(__file__).resolve().parents[3]/'research/tcad-incremental-2026-12-20/results/sharing'
    spec=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    out=defaultdict(int)
    strict=0
    witness=defaultdict(int)
    for w in spec['rows']:
        for b in range(3):
            z=json.loads((root/'runs'/f"{b}-{w['id']:03}.json").read_text(encoding='utf8'))
            pred={'circuit':('code',),'dem':('circuit',),'samples':('circuit',),
                'predictions':('dem','samples'),'logical_failure':('predictions','samples')}
            if w['family']=='Surface':pred.update(circuit=(),dem=())
            fields=dict(code=('code',),circuit=('code','extractor','noise','rounds'),
                dem=('decompose_errors',),samples=('seed','shots'),
                predictions=('decoder','decoder_seed'),logical_failure=())
            if w['family']=='Surface':fields.update(circuit=('distance','rounds','physical_error_rate'),
                dem=('distance','rounds','prior','decompose_errors'),predictions=())
            fields['samples']=('sampler_seed','shots')
            keys=defaultdict(set)
            recipes=defaultdict(set)
            observed=defaultdict(set)
            for c,row,ref in zip(w['requests'],z['classes']['stage'],z['reference'],strict=True):
                for u,k in row.items():
                    recipes[u].add(k)
                    observed[u].add(ref[u]['id'])
                    keys[u].add((tuple(c[v] for v in fields[u]),tuple(ref[v]['id'] for v in pred.get(u,()))))
            clen=sum(map(len,keys.values()))
            assert clen==z['runs']['mandala']['calls'],(w['id'],b,clen,z['runs']['mandala']['calls'])
            strict+=clen<sum(map(len,recipes.values()))
            for u,ids in keys.items():
                out[u]+=len(recipes[u])-len(ids)
                witness[u]+=len(recipes[u])-len(observed[u])
    return dict(by_stage=dict(out),improved_conditions=strict,total=sum(out.values()),
        native_witness=dict(witness),native_witness_total=sum(witness.values()))

def separator_case():
    shared=''.join(f'error(0.01) D{i}\n' for i in range(4))
    a,b=(stim.DetectorErrorModel(shared+'error(0.1) D0 D1'+sep+'D2 D3 L0') for sep in (' ^ ',' '))
    assert a!=b and signature(a)==signature(b) and exhaustive_law(a)==exhaustive_law(b)
    shots=np.array([[x>>j&1 for j in range(4)] for x in range(16)],dtype=np.uint8)
    sa,sb=[pm.Matching.from_detector_error_model(v).decode_batch(shots).ravel() for v in (a,b)]
    valid=sorted({x%16 for x,mass in enumerate(exhaustive_law(a)) if mass>0})
    assert len(valid)==16
    different=[n for n in valid if sa[n]!=sb[n]]
    assert different==[12,13,14,15]
    return dict(positive_syndromes=len(valid),different=different,
        with_separator=sa.tolist(),without_separator=sb.tolist())

def main():
    root=Path(__file__).resolve().parents[3]/'research/tcad-incremental-2026-12-20/results/scalability'
    rows,changed=surface()
    ans=dict(tiny_distinct=small(),tiny_checks=3072,real=rows,
        real_seeded_disagreements=changed,separator_case=separator_case(),content=content(),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'law.json').write_text(json.dumps(ans,indent=2,allow_nan=False),encoding='utf8')
    print(ans['tiny_distinct'],ans['tiny_checks'],len(rows),changed,ans['content'],max(r['seconds'] for r in rows))
if __name__=='__main__':main()
