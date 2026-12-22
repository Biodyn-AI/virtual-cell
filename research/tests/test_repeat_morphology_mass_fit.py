import pandas as pd
import pytest
from repeat_morphology_mass_fit import responses


def test_rejects_receiving_labels_and_preserves_missing():
    early = pd.DataFrame(
        {
            "track_id": ["a", "b", "c"],
            "role": ["calibration", "calibration", "test"],
            "mass4": [32, 14, 100],
        }
    )
    observed = pd.DataFrame({"track_id": ["a", "b"], "mass8": [64, None]})
    y = responses(early, observed)
    assert y[0] == 1 and pd.isna(y[1:]).all()
    with pytest.raises(ValueError):
        responses(early, pd.DataFrame({"track_id": ["a", "c"], "mass8": [64, 110]}))
