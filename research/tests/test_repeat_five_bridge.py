import numpy as np
import pytest

from scripts import repeat_five_bridge as model
from scripts.repeat_pattern_target import BITS, codes, thresholds
from scripts.repeat_percentile_score import percentile
from scripts.repeat_percentile_projection import project


def example():
    rng=np.random.default_rng(433)
    y=rng.poisson(1.5,(4,128,6))
    y[0,:,1]=0
    return y,rng.dirichlet(np.full(64,.2),(3,47))


def test_exact_mean_of_each_bit_including_ties():
    y,_=example()
    y[2]=0
    for v in y:
        center,ix,delta=model.reference(v)
        np.testing.assert_array_equal(ix,codes(v,thresholds(v)))
        np.testing.assert_array_equal(delta+center[ix],percentile(v))
        for j in range(6):
            for bit in (0,1):
                subset=BITS[ix,j]==bit
                if subset.any():
                    assert abs(delta[subset,j].sum())<1.e-14
    np.testing.assert_allclose(model.reference(y[2])[0],(.5+BITS*.5))


def test_prior_excludes_the_current_person_and_residual_permutation():
    y,_=example()
    tables=model.tables(y)
    assert tables.shape==(4,5,64,6)
    assert np.max(abs(tables[:,3]-tables[:,4]))>1.e-4
    person=0
    others=[model.reference(row) for row in y[1:]]
    center,ix,delta=model.reference(y[person])
    for j in range(64):
        pool=np.concatenate([d[k==j] for _,k,d in others])
        prior=pool.sum(0)/(len(pool)+32)
        chosen=delta[ix==j]
        full=(chosen.sum(0)+16*prior)/(len(chosen)+16)
        np.testing.assert_allclose(tables[0,3,j],(center[j]+full).clip(0,1))
        np.testing.assert_allclose(tables[0,1,j],(center[j]+prior).clip(0,1))
    np.testing.assert_array_equal(tables,model.tables(y))


def test_forecast_contract_and_matched_independent_laws():
    y,p=example()
    table=model.tables(y)[2]
    q=model.predict(table,p)
    assert q.shape==(8,47,6)
    np.testing.assert_allclose(q.mean(1),.5,atol=1.e-13)
    np.testing.assert_allclose(q[-1],project(p[0]@table[3]),atol=1.e-14)
    np.testing.assert_allclose(q[0],project(.5*(p[0]@BITS)),atol=2.e-14)
    p[0]=1/64
    q=model.predict(table,p)
    np.testing.assert_allclose(q[3],q[-1],atol=2.e-14)
    np.testing.assert_allclose(q[-1],.5,atol=1.e-13)


def test_alignment_and_bad_inputs():
    y,p=example()
    with pytest.raises(ValueError):model.tables(y[:,1:])
    with pytest.raises(ValueError):model.tables(y[:1])
    table=model.tables(y)[0]
    with pytest.raises(ValueError):model.predict(table,p[:2])
    with pytest.raises(ValueError):model.predict(table[1:],p)
    p[0,2,7]=np.nan
    with pytest.raises(ValueError):model.predict(table,p)
