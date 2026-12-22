import numpy as np
import pytest

from scripts.repeat_percentile_folds import groups, training_mass


def test_keep_studies_and_repeated_visits_together():
    names = ['Xvir-a','P1_0','Cambridge-a','P2_7','Berlin-a','P1_2','Xvir-b']
    study, split = groups(names)
    assert list(study) == ['Xvir','NewYork','Cambridge','NewYork','Berlin','NewYork','Xvir']
    assert list(split) == [0,2,1,2,0,2,0]
    weights = np.array([3,5,4,3,7,9,1], float)
    mass = training_mass(weights, split, 2)
    np.testing.assert_allclose(mass, [3/15,0,4/15,0,7/15,0,1/15])
    assert weights[1] == 5


def test_malformed_sources():
    with pytest.raises(ValueError):
        groups(['P6_0','P7_0'])
    with pytest.raises(ValueError):
        training_mass(np.ones(3), np.array([2,2,2]), 2)
