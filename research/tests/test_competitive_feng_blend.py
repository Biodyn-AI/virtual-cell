from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_fresh_roster_excludes_prior_and_accepts_small_eligible_cohort():
    from competitive_feng_blend import roster
    assert roster(["B","B","A","C","D"],["A","B","C"],{"B","C"},500)==["A"]


def test_jackknife_removes_identity_from_truth_and_competitor_axes():
    from competitive_feng_blend import identity_statistic
    from competitive_specificity import paired_excess
    rng=np.random.default_rng(94)
    y=rng.normal(size=(7,6)); forecast=rng.normal(size=(7,6))
    statistic,loo=identity_statistic(y,forecast)
    np.testing.assert_allclose(statistic,paired_excess(y,forecast).mean())
    for i in range(len(y)):
        keep=np.arange(len(y))!=i
        np.testing.assert_allclose(loo[i],paired_excess(y[keep],forecast[keep]).mean())
