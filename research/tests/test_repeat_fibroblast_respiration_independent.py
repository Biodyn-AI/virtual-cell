from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_independent_reviewer_counts_each_date_donor_and_plate_once():
    from repeat_fibroblast_respiration_independent import grouped_loss

    metadata = [
        {"date": "1", "donor": "a", "plate": "p"},
        {"date": "1", "donor": "a", "plate": "p"},
        {"date": "1", "donor": "a", "plate": "q"},
        {"date": "1", "donor": "b", "plate": "p"},
        {"date": "2", "donor": "a", "plate": "r"},
    ]
    mae = grouped_loss(
        np.array([[0, 1], [2, 2], [5, 4], [12, 7], [20, 10.0]]), metadata
    )
    np.testing.assert_allclose(mae, [13.75, 7.4375])
