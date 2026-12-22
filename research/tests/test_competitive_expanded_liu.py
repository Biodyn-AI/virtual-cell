import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_matching_validation_uses_only_non_intervention_readouts_and_development_origin():
    from competitive_expanded_liu import validation_score

    truth = np.array([[99., 10., 21., 30., 11.], [88., 11., 20., 31., np.nan]])
    pred = truth.copy()
    pred[:, 0] *= -100
    center = np.array([0., 10., 20., 30., 10.])
    mask = np.array([False, True, True, True, True])
    assert validation_score(pred, truth, center, mask, minimum=3) == pytest.approx(1.)
    assert validation_score(np.tile(center, (2, 1)), truth, center, mask, minimum=3) == 0.


def test_similarity_uses_training_mean_and_excludes_intervention_columns():
    from competitive_expanded_liu import similarities

    donor = np.array([[0., 1., -1.], [1., -1., 1.], [2., 4., -4.]])
    subset = np.array([False, True, True])
    kwargs = (np.array([0, 1]), np.array([2]), subset)
    gram, cross = similarities(donor, *kwargs)
    leaked = donor.copy()
    leaked[:, 0] = [1e6, -1e7, 1e3]
    np.testing.assert_allclose(gram, [[1., -1.], [-1., 1.]])
    np.testing.assert_allclose(cross, [[1., -1.]])
    for a, b in zip((gram, cross), similarities(leaked, *kwargs)):
        np.testing.assert_allclose(a, b)


def test_rejects_overlap_between_supplied_recipient_partitions(tmp_path):
    from competitive_expanded_liu import read_panels

    names, genes = list("ABCDE"), list("ABCDEXYZ")
    parts = dict(development=["A", "B"], validation=["C"], test=["D", "E"])
    for file, rows in (("source", names), ("development", ["B", "D"]), ("validation", ["C"])):
        np.savez_compressed(tmp_path / (file + ".npz"), targets=rows, genes=genes, effect=np.ones((len(rows), len(genes))))
    with pytest.raises(ValueError, match="development"):
        read_panels(tmp_path, dict(splits=parts, genes=genes))


def test_neighbor_forecast_uses_training_outcomes_and_handles_no_positive_matches():
    from competitive_expanded_liu import neighbor_weights

    weights = neighbor_weights(np.array([[.1, .3, -.4], [-.2, -.9, -.1]]), 2)
    np.testing.assert_allclose(weights[0], [.25, .75, 0.])
    np.testing.assert_allclose(weights[1], [0., 0., 0.])
