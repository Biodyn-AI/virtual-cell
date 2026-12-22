import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_no_donor_validation_rewards_identity_and_calibrates_amplitude():
    from competitive_pathway_reference import validation

    centered = np.array([[2., -1., 0., -1.], [-2., 1., 1., 0.], [0., 1., -2., 1.]])
    mean = np.array([.5, .4, 1., 2.])
    score, gain = validation(centered + mean, 4. * centered + mean, mean, np.arange(4))
    assert score > 1. and gain == .25
    common = np.tile(centered[0] + mean, (3, 1))
    wrong, _ = validation(centered + mean, common, mean, np.arange(4))
    assert wrong == pytest.approx(0.)


def test_holds_are_disjoint_from_all_previous_development_identities():
    from competitive_pathway_reference import check_targets

    with pytest.raises(ValueError, match="overlap"):
        check_targets(["A"], ["B"], ["B", "C"], ["A", "B", "C"])
    with pytest.raises(ValueError, match="axis"):
        check_targets(["A"], ["B"], ["Q"], ["A", "B", "C"])
