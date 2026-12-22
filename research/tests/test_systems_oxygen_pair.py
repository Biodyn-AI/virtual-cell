from itertools import product

import numpy as np
import pytest

from scripts import systems_oxygen_pair as pair
from vhcell.systems_field import build_field


def toy():
    labels = ['688.zero','regional_core','regional_mixed','regional','assay_only','assay_alone']
    names,spec = build_field(labels)
    forecasts = np.random.default_rng(772).normal(size=(len(labels),10))
    truth = (forecasts[1]+forecasts[2])*.5+.02
    errors = np.array([np.abs(truth - w*forecasts[i] - (1-w)*forecasts[j]) for i,j,w in spec])
    sums = np.add.reduceat(errors,[0,3,7],axis=1).T
    return labels,names,spec,sums,np.array([3,4,3])


def test_exhaustive_bootstrap_and_mixture_eligibility():
    labels,names,spec,sums,counts = toy()
    draws = np.array([np.bincount(d,minlength=3) for d in product(range(3),repeat=3)])
    losses = np.array([(row[:,None]*sums).sum(0)/(row @ counts) for row in draws])
    summary,fixed = pair.compare(labels,names,spec,sums,counts,draws,chunk=4)
    for k in pair.FOCAL:
        i = names.index(k)
        active = [j for j in range(len(names)) if j!=i]
        field = summary[k]['field']
        assert field['rivals']==len(active)
        individual = losses[:,active]-losses[:,[i]]
        limits = np.quantile(individual,pair.Q,axis=0)
        np.testing.assert_allclose(fixed[k]['absolute'][:,active],limits,atol=1.e-13)
        np.testing.assert_allclose(field['absolute'],np.quantile(individual.min(1),pair.Q))
        np.testing.assert_allclose(field['percentage'],np.quantile(
            100.*individual.min(1)/losses[:,active].min(1),pair.Q))
        for omitted in range(len(counts)):
            subset = np.arange(len(counts))!=omitted
            risk = sums[subset].sum(0)/counts[subset].sum()
            best = min(active,key=lambda j:risk[j])
            assert field['omit_winner'][omitted] == names[best]
            assert field['omissions'][omitted]==pytest.approx(risk[best]-risk[i])
        assert summary[k]['singles']['rivals']==len(labels)-int(k in labels)
        assert np.isnan(fixed[k]['absolute'][:,i]).all()
    assert summary[pair.PAIR]['field']['gain']>0
    assert summary['regional']['field']['gain']<0


def test_reject_reordered_or_missing_members():
    labels,names,spec,sums,counts=toy()
    weights = np.eye(3,dtype=int)*3
    with pytest.raises(ValueError):
        pair.compare(labels,names[::-1],spec,sums,counts,weights)
    with pytest.raises(ValueError):
        pair.compare(labels,names,spec,sums[:,:-1],counts,weights)


def test_same_nominee_must_pass_all_deletions_and_both_labs():
    def case(winner):
        return {'runs':[{'draws':k, 'summary':{
            method:{'field':dict(gain=1.,absolute=[1.]*6,omissions=[1.,1.] if winner==method else [-1.,1.])}
            for method in pair.FOCAL}} for k in (16384,65536)]}
    left = case(pair.PAIR)
    right = case('regional')
    assert not any(pair.decision(left,right).values())
    assert pair.decision(left,left)[pair.PAIR]
    right['runs'].pop()
    with pytest.raises(ValueError):
        pair.decision(left,right)


def test_consistency_between_scoring_entry_and_independent_protocol():
    library = pair.inputs()
    assert library['study']==772 and library['protocol']==pair.PLAN_PIN
    assert library['q']==pair.Q and library['nominees']==list(pair.FOCAL)
    assert 'scripts/systems_oxygen_pair.py' in library['files']
    assert library['assessment_protocol']==pair.assay.PLAN_PIN
