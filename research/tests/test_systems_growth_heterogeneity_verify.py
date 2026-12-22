"""Independent eligibility, fold and CDF calculations."""
import numpy as np
import pandas as pd
from scripts import systems_growth_heterogeneity_score as scorer
from scripts import systems_growth_heterogeneity_verify as audit


def test_fields():
    labels = [str(i) for i in range(282)]+scorer.src.NAMES
    names,ix = scorer.old.mix(labels)
    keys,members = audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),scorer.groups(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_distribution_replay():
    rng = np.random.default_rng(907)
    support = np.sort(rng.normal(70.,25.,(20,4)),axis=1)
    support[:,3] = rng.normal(100.,40.,20)
    query = np.sort(rng.normal(70.,25.,(9,3)),axis=1)
    start = rng.normal(90.,30.,len(query))
    expected = scorer.src.distributions(support,query,start)
    rebuilt = np.stack([audit.profile(support,q,s) for q,s in zip(query,start)],axis=1)
    np.testing.assert_allclose(rebuilt,expected,rtol=0.,atol=2.e-10)


def test_folds():
    rows = pd.DataFrame(dict(experiment=['a']*10,plate=list('aabbcdefgh'),pair=list('xyyzuabcxp')))
    expected = scorer.src.assignment(rows,8)
    np.testing.assert_array_equal(audit.folds(rows[:8],rows[8:]),expected)
