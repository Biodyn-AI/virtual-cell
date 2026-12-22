"""Independent score reviewer tests with synthetic ties and re-selection."""
import numpy as np
import pytest
from scripts import systems_protein_shared_rank_verify as audit
from scripts import systems_protein_shared_rank_score as score


def test_formula_and_pair_order():
    rng = np.random.default_rng(51)
    targets = rng.integers(0,5,(17,6))
    truth = np.stack([((v>targets)+.5*(v==targets)).mean(0) for v in targets])
    np.testing.assert_allclose(audit.ranks(targets),truth,rtol=0.,atol=1.e-15)
    p = rng.random((10,17,6))
    names = [str(i) for i in range(10)]
    labels,loss = score.losses(p,truth,names)
    assert audit.names(names,True)==labels
    np.testing.assert_allclose(audit.losses(p,targets),loss,rtol=0.,atol=1.e-14)


def test_direct_prior_minimum_matches_and_detects_alterations():
    rng = np.random.default_rng(832)
    m = rng.uniform(.03,.07,(8,18))
    y = rng.uniform(.04,.06,8)
    counts = {n:score.old.ceiling.counts(len(m),2,n) for n in (25,70)}
    contests = {k:(c@m).min(1)/len(m) for k,c in counts.items()}
    leave = ((m.sum(0)-m)/(len(m)-1)).min(1)
    index = m.mean(0).argmin()
    row = score.old.base.contrast(y,str(index),int(1+(m.mean(0)<y.mean()).sum()),18,
                                  m.mean(0).min(),leave,contests,counts)
    def rescan(x,w):
        return (w@(x[:,:-1]-x[:,[-1]])).min(1)
    weights = {n:c/len(m) for n,c in counts.items()}
    reference = audit.pool(m,list(map(str,range(18))),weights,rescan)
    audit.review(y,row,reference,weights)
    row['omissions'][0] += .1
    with pytest.raises(AssertionError):
        audit.review(y,row,reference,weights)
    row['omissions'][0] -= .1
    row['absolute'][25]['99.375'][0] += .01
    with pytest.raises(AssertionError):
        audit.review(y,row,reference,weights)
