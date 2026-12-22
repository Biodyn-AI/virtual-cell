"""Independently verify row pooling, inactive markers, ties and ablation indices."""
import numpy as np
from scripts import systems_protein_costain as predictor
from scripts import systems_protein_costain_verify as replay


def test_reviewer_tilt():
    rng = np.random.default_rng(42)
    y = rng.integers(0,7,(5,128,6))
    y[0,:,0] = 4
    y[:,:,4] = 0
    y[:,:,5] = y[:,:,1]
    direct = rng.random((153,6))
    for j in (0,2):
        result = replay.recover(y,j,direct)
        np.testing.assert_allclose(result,predictor.features(y,j,direct),atol=2e-13,rtol=0.)


def test_control_definitions():
    assert replay.NAMES==predictor.NAMES
    for (mode,ids,n),(key,indices,width) in zip(predictor.selections(),replay.selections(),strict=True):
        assert mode==key and width==n
        np.testing.assert_array_equal(ids,indices)
