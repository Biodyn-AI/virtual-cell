from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_matched_lung_culture_uses_earlier_replicates():
    from repeat_respiration_lung_forecast import earlier_culture

    f = pd.DataFrame(
        {
            "lab": ["USC"] * 5,
            "date": ["20241205"] * 3 + ["20241217"] * 2,
            "donor": ["IMR90"] * 5,
            "condition": ["U6"] * 5,
            "culture": ["r1", "r1", "r2", "r1", "r2"],
        }
    )
    predictions = earlier_culture(
        f, np.array([2.0, 4.0, 11.0, np.nan, np.nan]), np.arange(3), np.arange(3, 5)
    )
    np.testing.assert_equal(predictions["same_culture"], [3, 11])
    np.testing.assert_equal(predictions["same_line_condition"], [7, 7])
