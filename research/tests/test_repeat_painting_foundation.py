from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_foundation import response_transform, restore_response


@pytest.mark.parametrize("kind", ["direct", "compressed", "residual"])
def test_response_transform_round_trip(kind):
    y = np.array([[-900.0, 2.0], [0.0, 2.0], [4.0, 2.0], [1532.0, 2.0]])
    offset = np.array([[-21.0, 3.0], [2.0, 4.0], [5.0, 8.0], [125.0, 3.0]])
    z, parameters = response_transform(y, offset, kind)
    assert np.isfinite(z).all()
    np.testing.assert_allclose(restore_response(z, offset, parameters), y, atol=1e-10)
