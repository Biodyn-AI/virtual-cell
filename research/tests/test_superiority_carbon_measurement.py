from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from superiority_carbon_measurement import at_cutoff


def test_late_assay_values_never_enter_a_forecast():
    values = np.array([[1.0, 0.0], [0.8, 0.2], [0.6, 0.4], [0.4, 0.6], [0.1, 0.9]])
    a = at_cutoff([0, 1, 2, 3, 6], values, 2, 6)
    values[3:] = [[0.99, 0.01], [0.75, 0.25]]
    b = at_cutoff([0, 1, 2, 3, 6], values, 2, 6)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
