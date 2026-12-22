from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_restoration_changes_only_donor_direction_and_preserves_null_direction():
    from competitive_population_shrink30_direction import restore

    control = np.array([1.0, 2.0, 1.0])
    old = np.array([[3.0, 4.0, 5.0], [3.0, 4.0, 5.0]])
    tapered = np.array([[2.0, 3.0, 3.0], [2.0, 3.0, 3.0]])
    donors = np.array([[3.0, 4.0, 1.0], control])
    expected = np.array([[3.0, 4.0, 3.0], tapered[1]])
    np.testing.assert_array_equal(restore(control, old, tapered, donors), expected)
    opposite = 2 * control - donors
    np.testing.assert_array_equal(restore(control, old, tapered, opposite), tapered)


def test_development_gate_requires_every_validation_endpoint():
    from competitive_population_shrink30_direction import qualifies

    baseline = dict(pds=0.9, des=0.33, precision=0.22, aggregate=0.36, mae=0.29)
    proposed = dict(pds=0.91, des=0.33, precision=0.23, aggregate=0.37, mae=0.28)
    assert qualifies(proposed, baseline)
    for key in ('pds', 'precision', 'aggregate', 'mae'):
        assert not qualifies({**proposed, key: baseline[key]}, baseline)
    assert not qualifies({**proposed, 'des': 0.32}, baseline)
