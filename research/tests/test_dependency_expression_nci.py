import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dependency_expression_nci import annotate_chemicals, anchor


def test_strict_stereo_and_one_to_one_nsc_ids():
    import pandas as pd

    base = {
        "inchikey": "A" * 14 + "-" + "B" * 10 + "-N",
        "ctrp2_inchikey": "A" * 14 + "-" + "B" * 10 + "-N",
        "nci_inchikey": "A" * 14 + "-" + "B" * 10 + "-N",
    }
    rows = [
        dict(**base, nci_id="3.0;4.0", ctrp2_master_cpd_id="1"),
        {
            **base,
            "nci_id": "9",
            "ctrp2_master_cpd_id": "2",
            "nci_inchikey": "A" * 14 + "-" + "C" * 10 + "-N",
        },
    ]
    assert annotate_chemicals(pd.DataFrame(rows), [1, 2], {3, 4, 9}) == {1: 3}


def test_constant_calibration_uses_recipient_intercept():
    q = np.zeros((12, 2))
    y = np.ones((4, 2)) * np.array([0.3, 0.7])
    gold = anchor(q, y, np.arange(4), np.arange(4, 12))
    np.testing.assert_allclose(gold, np.tile([0.3, 0.7], (8, 1)))
