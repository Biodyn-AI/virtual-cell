"""Study 988. No evasion of missing evidence by standardization or intercept."""
import numpy as np
import pandas as pd
from test_systems_growth_edges import labels
from scripts import systems_growth_thinning as m
from scripts import systems_growth_thinning_score as score


def test_partners_count_once_under_reversals_exclusions_and_doses():
    rows = pd.DataFrame(dict(first=list('acadaab'),second=list('cabdbba'),
        dose_a=[1,1,1,1,2,1,1],dose_b=[1]*7,line=list('xxyyxxy')))
    # Use explicit supports to avoid counting the focal b and to allow a second partner.
    rows.loc[3,['first','second']] = ['a','d']
    rows.loc[4,'second'] = 'e'
    rates = m.coverage(rows.iloc[:5],rows.iloc[5:])
    np.testing.assert_array_equal(rates,[[.5,0],[0,.5]])


def test_absent_features_are_hidden_after_scaling():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6,88))
    z = rng.normal(size=(6,16))
    z[:,11] = [1,3,2,5,0,1]
    obs = m.standardize(x,z,4,[z[:4]])
    hidden = obs[-2,88:]
    assert obs.shape==(6,105) and not hidden.any() and obs[-1,-1]==1.


def test_hard_zero_and_attenuation():
    arms = m.predict(np.arange(4.),np.ones(4),np.zeros(4),np.ones(4),np.array([0,8,16,8]),
                     np.array([4,8,8,0]),np.tile([2.,0.],(2,4,1)))
    np.testing.assert_allclose(arms[:,-1],[0.,1.25,2+1/3,3.])
    np.testing.assert_array_equal(arms[:,3],[0,2,3,4])


def test_registry_preserves_old_groups_and_excludes_nominee():
    old = m.prior.src.prior.src
    previous = labels()+old.primary.NAMES+old.prior.src.NAMES+old.NAMES+m.prior.src.NAMES
    names,entries,groups = m.prior.field(previous)
    field,extended,current = score.field(previous+m.NAMES)
    assert field[:len(names)]==names and field[-1]=='thinning988' and not (extended[:-1]==728).any()
    np.testing.assert_array_equal(extended[:len(entries)],entries)
    for k,g in groups.items():
        np.testing.assert_array_equal(current['984_'+k],g)
    assert [len(current[k]) for k in ('all','singles','controls','matched','new_matched')]==[82131,404,45,1485,28]
    assert len(current)==52
