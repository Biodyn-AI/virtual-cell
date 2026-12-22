import numpy as np
import pytest

from scripts import systems_redistribution_priority_audit as audit


def test_ties_account_for_sum_order():
    scores = np.array([4.,4.+1.e-13,5.,4.+1.e-7,1.,4.-1.e-13])
    assert audit.ties(scores,0)==dict(rank=3,tied=3)
    assert audit.ties(scores,2)==dict(rank=1,tied=1)
    with pytest.raises(ValueError):
        audit.ties(np.array([1.,np.nan]),0)


@pytest.mark.parametrize('kind',['conditional','control'])
def test_exact_alias_and_counterexample(kind):
    names = list(audit.IDENTITIES[kind][:3])
    values = np.random.default_rng(42).normal(size=(3,60,2))
    w = audit.IDENTITIES[kind][3]
    values[0] = w*values[1]+(1.-w)*values[2]
    assert audit.alias(kind,names,values)==0.
    values[0,2,1] += .005
    with pytest.raises(ValueError):
        audit.alias(kind,names,values)


@pytest.mark.parametrize('kind',['conditional','control'])
def test_definitions_include_half_prediction_and_secondary_alias(kind):
    roster = audit.definitions(kind)
    assert roster['columns'][-1]=='measurement'
    assert len(roster['columns'])==len(roster['terms'])+1
    assert roster['secondary_alias'] in roster['groups'][audit.IDENTITIES[kind][0]]['field']
    for model,(own,half) in roster['rescalings'].items():
        assert roster['columns'][own]==model
        i,j,w = roster['terms'][half]
        assert w==.5 and i==1 and j==own


def test_zero_and_shrinkage_live_in_separate_forecast_files(tmp_path):
    p = np.arange(60.).reshape(20,3)
    zeros = dict(common=np.arange(20),labels=['688.zero'],predictions=np.zeros((1,20,3)))
    np.savez(tmp_path/'817.npz',**zeros)
    np.savez(tmp_path/'818.npz',common=np.arange(20),
             labels=['transport_median','transport_shrunk'],predictions=np.stack((p,.5*p)))
    with np.load(tmp_path/'818.npz') as submitted:
        assert audit.control_alias(submitted,tmp_path/'817.npz')==0.
        zeros['predictions'][0,1,1] = 1.
        np.savez(tmp_path/'817.npz',**zeros)
        with pytest.raises(ValueError):
            audit.control_alias(submitted,tmp_path/'817.npz')
