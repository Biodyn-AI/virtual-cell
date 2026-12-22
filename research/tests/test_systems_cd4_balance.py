import gzip
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.special import softmax
from scripts import systems_cd4_balance as m


@pytest.mark.parametrize('rate',[.02,.37,.998])
def test_constraints_preserve_conditionals_and_odds_ratios(rate):
    logits = np.random.default_rng(42).normal(size=(41,13))
    original = softmax(logits,axis=1)
    for count in (3,12):
        balanced = m.balance(original,rate,count)
        np.testing.assert_allclose(balanced.sum(1),1.,rtol=0.,atol=2.e-15)
        masses = balanced[:,1:].reshape(41,count,-1).sum(2)
        np.testing.assert_allclose(masses.mean(0),rate/count,rtol=0.,atol=1.e-12)
        # One offset per category and one per row must explain every change.
        change = np.log(balanced/original)
        np.testing.assert_allclose(np.diff(change,axis=1),np.tile(np.diff(change[0]),(41,1)),atol=1.e-12)
        if count==3:
            np.testing.assert_allclose(change[:,1:5],np.repeat(change[:,1:2],4,axis=1),atol=1.e-12)
    fixed = m.balance(original,1.-original[:,0].mean(),12,fixed=True)
    np.testing.assert_allclose(fixed[:,0],original[:,0],atol=1.e-14)
    np.testing.assert_allclose(fixed[:,1:].mean(0),(1-original[:,0].mean())/12,rtol=0.,atol=1.e-12)
    expected = (fixed@(np.tril(np.ones((13,13)))-.5*np.eye(13)))@fixed.mean(0)
    np.testing.assert_allclose(m.midrank(fixed),expected,atol=1.e-14)


def test_refuse_nonfinite_unsupported_or_inconsistent_mass():
    p = np.ones((10,13))/13
    for target in (0.,1.,np.nan):
        with pytest.raises(ValueError):
            m.balance(p,target,12)
    with pytest.raises(ValueError):
        m.balance(p,.4,12,fixed=True)
    with pytest.raises(ValueError):
        m.balance(p,.4,5)
    p[0,2] = np.nan
    with pytest.raises(ValueError):
        m.balance(p,.4,12)


def test_roster_keeps_the_entire_previous_field():
    with gzip.open(Path(__file__).parents[1]/'results/systems_cd4_populations_score_comparisons.json.gz') as f:
        last = json.load(f)
    labels,spec,groups = m.roster(last['methods'])
    assert len(labels)==len(spec)==len(set(labels))==88452
    assert [labels[i] for i in groups['previous'][1]]==last['labels']
    assert len(groups['full'][1])==88451
    assert len(groups['separate'][1])==87725
    assert all(242 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==242 and len(groups['conventional_public'][1])==1001
    for name in m.NAMES[:-1]+['shared916','precision942','reconcile947','populations953']:
        assert groups[name]==(242,[labels.index(name)])
    raw = labels.index('balanced957/full')
    assert raw not in groups['raw_full'][1] and len(groups['raw_full'][1])==88451
    assert groups['raw_previous']==(raw,[labels.index('distribution930/full')])
