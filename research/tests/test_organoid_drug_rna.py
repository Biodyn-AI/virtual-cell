from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from organoid_drug_rna import donor_assays, published_scores, ridge, standardize


def test_donor_average_excludes_partly_assayed_multispecimen_case():
    meta = pd.DataFrame({'Patient number':[1,1,2,2,3], 'Organoid':['A','B','C','D','E']})
    a = pd.DataFrame({'drug':[1.,2.,4.,8.]}, index=['A','C','D','E'])
    held = donor_assays(meta, a)
    assert held.index.tolist() == [2,3]
    np.testing.assert_array_equal(held['drug'], [3.,8.])


def test_published_sensitivity_signature_points_toward_lower_auc():
    x = pd.DataFrame({'A':[4.,3.,1.,0.], 'B':[3.,2.,1.,0.], 'X':[0.,0.,0.,0.]})
    score, coverage = published_scores(x, {'drug':['A','B']})
    assert coverage['drug']['used'] == 2
    assert np.all(np.diff(score[:,0]) > 0)


def test_ridge_predicts_zero_center_on_source_center_with_constant_column():
    a = standardize(np.array([[0.,2.],[1.,2.],[2.,2.]]))
    y = np.array([0., .5, 1.])
    p = ridge(a, y, np.zeros((2,2)), 1.)
    np.testing.assert_allclose(p, .5)


def test_weighted_rank_correlation_matches_resampling_with_ties():
    from scipy.stats import spearmanr
    from organoid_drug_rna_score import weighted_spearman
    a = np.array([3., 1., 1., 9.]); p = np.array([7., 2., 4., 1.])
    weights = np.array([[2,2,1,1],[0,2,1,1]])
    expected = [spearmanr(np.repeat(a,w),np.repeat(p,w)).statistic for w in weights]
    np.testing.assert_allclose(weighted_spearman(a,p,weights), expected)
    np.testing.assert_array_equal(weighted_spearman(a,np.ones(4),weights), [0.,0.])
