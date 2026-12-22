import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_replicate_growth_phenopop_joint import inputs


def test_time_first_run_second_concentration_last_with_own_seeding():
    cs = [
        dict(
            curve=["Nyman", "Nyman original", "DMSO", "Original", "A2058", str(i), "D"],
            dose=[0, 1, 2],
            count24=[200 + i, 30 + i, 40 + i],
            count48=[300 + i, 50 + i, 60 + i],
            wells=[6, 1, 1],
        )
        for i in [3, 1, 2]
    ]
    doses, runs, records = inputs(cs)
    assert runs == ["1", "2", "3"]
    np.testing.assert_array_equal(records[:, 1, :], [[202, 32, 42], [302, 52, 62]])
    with pytest.raises(ValueError):
        inputs([*cs[:2], dict(cs[2], dose=[0, 1, 3])])
