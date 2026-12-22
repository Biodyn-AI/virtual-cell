import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_mcf10a_multicenter_independent import patterns, distribution


def test_compressed_reselection_matches_all_ordered_drug_and_series_draws():
    tensor = np.array(
        [[[0.2, 0.1, 0.9], [0.3, 0.7, 0.1]], [[0.4, 0.3, 0.1], [0.2, 0.1, 0.5]]]
    )
    du, mass, _, _ = distribution(tensor, True)
    exact = []
    for sr in itertools.product(range(2), repeat=2):
        for drug in itertools.product(range(2), repeat=2):
            errors = np.array([tensor[s, d] for s in sr for d in drug]).mean(axis=0)
            exact.append(min(errors[1:]) - errors[0])
    reselected = du[:, 1:].min(axis=1) - du[:, 0]
    np.testing.assert_allclose(
        np.sort(np.repeat(reselected, mass)), np.sort(exact), atol=1e-14
    )
    a, n = patterns(8)
    assert a.shape == (6435, 8) and int(n.sum()) == 8**8


def test_shared_drug_draw_does_not_count_centers_as_independent():
    from repeat_mcf10a_multicenter_independent import joint_site_gain

    # In all three laboratories, drug A favors the nominee and drug B favors the rival equally.
    shape = np.array([[[0.0, 1.0], [1.0, 0.0]]])
    labs = {lab: (["A", "B"], shape, np.array([True, False])) for lab in "xyz"}
    report = joint_site_gain({"gr": labs}, 0, None)["gr/all"]
    assert report["number_of_centers_favoring_nominee"] == {
        "0": 3,
        "1": 0,
        "2": 0,
        "3": 1,
    }
    assert report["proportion_at_least_two"] == 0.25
