from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_e2f1_induction_transfer import donor_effect, scaled_prediction, panel_accuracy


def test_two_baselines_and_empty_vector_drift_are_accounted_for():
    # Two pairs start with different RNA abundances and vector drift. Both net effects are one doubling.
    cpm = {2:4, 5:16, 1:10, 3:20, 7:8, 10:24, 6:20, 8:30}
    differences = donor_effect(cpm)
    assert differences == pytest.approx([1., 1.])
    assert scaled_prediction(differences, .04, [2., 2.], [1., 4., -1.]) == pytest.approx([.5, 1., 0.])


def test_weak_discordant_or_nonsignificant_donor_uses_constant():
    for effect, fdr in (([1., -.3], .01), ([1., .24], .01), ([-.5, -.8], .051)):
        assert scaled_prediction(effect, fdr, [2., 2.], [1.]) == [0.]
    assert scaled_prediction([-1., -2.], .05, [2., 4.], [2.]) == [-1.]
    assert scaled_prediction([1., 1.], .01, [.9, 3.], [1.]) is None
    assert scaled_prediction([1., 1.], .01, None, [1.]) is None


def test_missing_gene_is_excluded_and_targets_are_equally_weighted():
    values = panel_accuracy({'x': [1., 3.], 'y': [2., 2.]}, {'x': [1., 1.], 'y': [0., 0.]}, ['x', 'y', 'z'])
    assert values['genes'] == ['x', 'y']
    assert values['mean']['conditional_mae'] == 1.5
    assert values['mean']['constant_mae'] == 2.
    assert values['by_replicate'][0]['conditional_mae'] == 1.
