from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def cell(start,end,mother=0,daughters=(),birth=0,split=0,missing=()):
    raw=np.full((5,2),np.nan)
    raw[start-1:end]=1.
    raw[list(missing)]=np.nan
    return SimpleNamespace(trace_start=start,trace_end=end,raw=raw,mother=mother,
        daughter=np.array(daughters),first_mito=birth,last_mito=split,cdk2_trace=np.ones(5))


def test_binary_event_and_unmatched_movements_conserve_every_frame():
    from division_counts import ledger
    tracks=[cell(1,2,daughters=(2,3),split=3),cell(3,5,mother=1,birth=3),cell(3,5,mother=1,birth=3),
            cell(1,5,missing=(2,)),cell(4,5)]
    vis,birth,mother,division,starts,ends,splits=ledger(tracks)
    assert list(vis.sum(0))==[2,2,2,4,4]
    assert list(splits)==[0,0,1,0,0]
    assert list(starts)==[0,0,0,2,0]
    assert list(ends)==[0,0,1,0,0]
    assert np.array_equal(np.diff(vis.sum(0)),(splits+starts-ends)[1:])
    assert birth.tolist()==[-1,2,2,-1,-1] and mother.tolist()==[-1,0,0,-1,-1]


def test_nonreciprocal_or_invisible_daughter_stays_unmatched():
    from division_counts import ledger
    t=[cell(1,2,daughters=(2,3),split=3),cell(3,5,mother=1,birth=3),cell(3,5,mother=0,birth=3)]
    assert ledger(t)[-1].sum()==0
    t[2]=cell(3,5,mother=1,birth=3,missing=(2,))
    assert ledger(t)[-1].sum()==0


def test_risk_interpolation_respects_maternal_state_and_numerical_grid():
    from division_counts import risks
    b={"age_known":[0,1,1,1,1,2.]}
    p=risks([[1,6,False,1],[2,9,True,1]],b)["age_known"]
    assert p[0]==.5
    assert p[1]==pytest.approx((1/(1+np.exp(-2))+1/(1+np.exp(-3)))/2)


def test_count_nuisance_selects_only_other_wells_and_accounts_for_entrants():
    from division_counts import nuisance
    cohorts={"a1":{"well":"a","N":100,"E":40,"other":6,"later":3,"starts":20,"ends":15,"eligible":4},
             "b1":{"well":"b","N":50,"E":10,"other":4,"later":1,"starts":9,"ends":4,"eligible":1}}
    rates=nuisance(cohorts,"b")
    assert rates==pytest.approx([.1,.03,.05,.1])
    cohorts["b1"]["other"]=9999
    assert nuisance(cohorts,"b")==pytest.approx(rates)


def test_origin_without_witnessed_six_hour_old_daughters_keeps_zero_contribution():
    from division_counts import nuisance
    row={"well":"a","N":4,"E":0,"other":1,"later":0,"starts":2,"ends":2,"eligible":0}
    assert nuisance({"a1":row},"b")==pytest.approx([.25,0.,0.,0.])
