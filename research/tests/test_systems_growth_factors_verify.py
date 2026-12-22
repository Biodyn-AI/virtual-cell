"""921. Independent grouping and individual donor calculations."""
import numpy as np
from scripts import systems_growth_factors_score as scorer
from scripts import systems_growth_factors_verify as audit


def test_complete_field():
    labels=[str(i) for i in range(291)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    keys,members=audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),scorer.groups(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_partial_history_and_robust_control():
    rng=np.random.default_rng(921)
    panel=rng.normal(size=(1,20))*20
    panel[0,16:]=np.nan
    line=np.arange(16,20)
    mean=rng.normal(size=20)
    scale=rng.uniform(3.,16.,20)
    load=rng.normal(size=(20,8))*.3
    offset=rng.normal(size=4)
    for mode in ('full','intercept','quadratic','displaced','constant'):
        latent=load*0 if mode=='intercept' else load
        expected=scorer.src.apply(panel,mean,scale,latent,np.zeros(4,int),line,offset,
                                  robust=mode!='quadratic',displaced=mode=='displaced')
        actual=audit.estimate(panel[0],mean,scale,latent,line,offset,mode)
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-10)
