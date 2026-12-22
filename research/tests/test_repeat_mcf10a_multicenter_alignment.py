import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_mcf10a_multicenter_alignment import align


def test_anchor_alignment_preserves_series_specific_offset_in_dose_interval():
    own = np.array([0.8, -0.4])
    pool = own + 0.12
    q = np.array([0.25, 0.75])
    shape = np.array([0.67, 0.02])
    assert np.allclose(align([0, 1], own, [0, 1], pool, q, shape), shape - 0.12)
    assert np.allclose(align([0, 1], own, [0, 1], own, q, shape), shape)
