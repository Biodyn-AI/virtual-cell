from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from organoid_rna_identity import compare_profiles

def test_recognizes_same_profiles_across_lab_offsets_and_does_not_match_across_tissues():
    rng = np.random.default_rng(42)
    a = rng.normal(3, 1, (6, 10))
    tissues = np.array(['gut']*3+['breast']*3)
    order = [4,2,0,3,1,5]
    b = a[order] + np.arange(10)
    comparable = compare_profiles(a, tissues, b, tissues[order])
    assert np.allclose(comparable[np.ix_(np.arange(6), np.argsort(order))].diagonal(), 1)
    assert np.isnan(comparable[0,0])

def test_small_tissues_are_unassessable():
    a = np.eye(4)
    t = np.array(['a','a','a','b'])
    corr = compare_profiles(a, t, a, t)
    assert np.isnan(corr[-1]).all()
