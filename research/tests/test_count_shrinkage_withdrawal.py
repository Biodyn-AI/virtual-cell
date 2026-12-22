from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from count_shrinkage_withdrawal import count_anchors, predict, select_rule


def test_equal_observed_fold_has_higher_reliability_at_higher_count():
    seed = count_anchors([10,1000,200,20], [20,2000,100,10])
    assert seed["raw"][0] == pytest.approx(seed["raw"][1])
    assert 0 < seed["weight"][0] < seed["weight"][1] <= 1
    assert max(abs(seed["shrunk"])) <= max(abs(seed["raw"]))


def test_identical_libraries_and_zeros_give_a_finite_neutral_prior():
    seed = count_anchors([10,20,0], [10,20,0])
    assert seed["prior_variance"] == 0.
    assert np.array_equal(seed["shrunk"], np.zeros(3))
    with pytest.raises(ValueError):
        count_anchors([10,-1], [5,10])


def test_retention_is_linear_in_abundance_and_uses_each_clock():
    anchor = np.array([1.,-1.])
    expected = np.log2((1+2**anchor)/2)
    assert np.allclose(predict(anchor,[1,2],"fraction_0.5"),[expected,expected])
    assert np.allclose(predict(anchor,[0,1],"days_1"),[anchor,expected])


def test_receiver_scores_never_participate_in_selecting_parameters():
    scores = {"left":{"a":[0,0],"b":[2,1]},"right":{"a":[0,1],"b":[3,2]},
              "target":{"a":[100,100],"b":[0,0]}}
    assert select_rule(scores, "target") == "a"


def test_paired_bulk_seed_repeats_the_single_pair_fold_and_reduces_sampling_noise():
    from score_count_shrinkage_johnson import paired_anchors
    base = np.array([15,1000,300,30])
    exposed = np.array([35,1900,170,12])
    single = count_anchors(base,exposed)
    raw, weight, _ = paired_anchors(np.column_stack([base,base,exposed,exposed]))
    assert np.allclose(raw,single["raw"])
    assert (weight > single["weight"]).all()
