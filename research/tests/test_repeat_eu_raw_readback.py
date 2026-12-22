from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_eu_raw_readback import drug_profile
from repeat_painting_data import normalize


def test_independent_vehicle_spatial_normalization_agrees_with_original_formula():
    rng = np.random.default_rng(9071)
    xy = rng.random((24, 2))
    y = rng.normal(size=(24, 3))
    ids = np.array(["DMSO"] * 16 + ["a", "b"] * 4)
    floor = np.array([0.5, 1.3, 1.9])
    ref = normalize(y, xy, ids == "DMSO", floor)
    actual = drug_profile(y, xy, ids, floor, ["b", "a"])
    np.testing.assert_allclose(
        actual, [ref[ids == "b"].mean(0), ref[ids == "a"].mean(0)], atol=1e-10
    )
