from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from predict_neural_pilot_confidence import prioritize

def test_two_pilots_produce_stable_priorities_with_no_held_inputs(tmp_path):
    studies = np.stack((np.eye(3), np.eye(3)))
    f = tmp_path / 'pilots.npz'
    np.savez(f, genes=['A', 'B', 'C'], targets=['X', 'Y', 'Z'], profiles=studies)
    rows = prioritize(f)
    np.savez(f, genes=['A', 'B', 'C'], targets=['Z', 'X', 'Y'], profiles=studies[:, [2,0,1]])
    assert rows == prioritize(f)
    assert sum(r['selected'] for r in rows) == 1
    assert all(r['pilot_margin'] == pytest.approx(1.5) for r in rows)

def test_rejects_duplicate_targets_and_nonfinite_response(tmp_path):
    f = tmp_path / 'pilots.npz'
    for names, x in [(['X','X'], np.zeros((2,2,2))), (['X','Y'], np.full((2,2,2), np.nan))]:
        np.savez(f, targets=names, genes=['A','B'], profiles=x)
        with pytest.raises(ValueError):
            prioritize(f)
