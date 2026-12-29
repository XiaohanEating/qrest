"""Checks for the supported contract and the scalability generator."""
from pathlib import Path
import sys
from fractions import Fraction
import numpy as np
import pytest
import stim
sys.path.insert(0,str(Path(__file__).resolve().parent))
from campaign import plan, run, dem, physical
from quotient import signature,exhaustive_law,separator_case,parity_witness

def test_unique_scale_and_sample_identities():
    for name,v in plan().items():
        seq=v['requests']
        assert len(seq)==len({tuple(sorted(c.items())) for c in seq})
        if name=='suppression':
            assert len(seq)==240
            assert len({(c['d'],c['p'],c['seed'],c['shots']) for c in seq})==80
            assert len({c['seed'] for c in seq})==80
        else:
            assert len(seq)==int(name.split('-')[0])
            assert sorted(tuple(c.values()) for c in seq)==sorted(tuple(c.values()) for
                c in plan()[name.split('-')[0]+'-grid']['requests'])
def test_minimal_complete_output_contract():
    cs=plan()['10-grid']['requests']
    direct=run(cs,'direct')
    for m in ['dataset','qrest','capped']:
        trial=run(cs,m)
        assert trial['rows']==direct['rows']
        assert trial['calls']['samples']==5
        assert trial['calls']['predictions']==10
        assert trial['rss_peak']>0

def test_repeat_shift_and_zero_masks():
    a=stim.DetectorErrorModel('repeat 2 {\nerror(0.125) D0 L0\nshift_detectors 1\n}\nerror(0.3) D0 D0')
    b=stim.DetectorErrorModel('detector D2\nerror(0.125) D1 L0\nerror(0.125) D0 L0')
    assert signature(a)==signature(b)
    assert exhaustive_law(a)==exhaustive_law(b)
    a=stim.DetectorErrorModel('error(0.125) D0 L0\nerror(0.0625) D0 L0')
    b=stim.DetectorErrorModel('error(0.171875) D0 L0')
    assert signature(a)==signature(b)==(1,1,((3,Fraction(21,32)),))
    with pytest.raises(ValueError):signature(stim.DetectorErrorModel('error(0.5) D0'))
def test_separator_is_joint_law_but_not_decoder_equivalence():
    assert len(separator_case()['different'])==4


def test_sparse_witness_with_equal_total_bias():
    a,b=(stim.DetectorErrorModel(x) for x in ('error(0.125) D0\nerror(0.25) D1','error(0.25) D0\nerror(0.125) D1'))
    w=parity_witness(signature(a),signature(b))
    assert w['support_size']==2 and w['tested']<=2
    assert w['parity'] in (1,2)


def test_effective_prior_equivalence_preserves_physical_distinction():
    a=dict(d=3,p=5,prior=22)
    b=dict(d=3,p=10,prior=11)
    assert dem(a,{})==dem(b,{})
    assert physical(a,{})!=physical(b,{})
