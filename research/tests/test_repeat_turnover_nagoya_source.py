import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_nagoya_source import early_columns, isotope_key, paired


def test_identify_physical_hours_and_fully_labeled_precursors():
    cols = [
        f"/run_{g}_{t}h_{r}.raw"
        for g in ("WT", "KO")
        for t in (6, 24)
        for r in (1, 2, 3)
    ]
    use = early_columns(cols)
    assert len(use) == 6 and all("_6h_" in k for k in use)
    with pytest.raises(ValueError):
        early_columns(cols[1:])
    assert isotope_key("AC(UniMod:4)K(UniMod:259)R(UniMod:267)", "ACKR") == (
        "AC(UniMod:4)KR",
        "heavy",
    )
    assert isotope_key("AC(UniMod:4)KR", "ACKR") == ("AC(UniMod:4)KR", "light")
    assert isotope_key("AC(UniMod:4)KR(UniMod:267)", "ACKR") is None
    assert isotope_key("AK(UniMod:267)", "AK") is None


def test_unequal_charge_and_missing_channel_do_not_make_isotope_pairs():
    rows = pd.DataFrame(
        [
            ["GENE", "P", "PEPTK", 2, "PEPTK", 1, 80.0],
            ["GENE", "P", "PEPTK", 2, "PEPTK(UniMod:259)", 1, 20.0],
            ["GENE", "P", "PEPTK", 3, "PEPTK", 1, 800.0],
            ["GENE", "P", "AAAK", 2, "AAAK", 1, 66.0],
        ],
        columns=[
            "Genes",
            "Protein.Group",
            "Stripped.Sequence",
            "Precursor.Charge",
            "Modified.Sequence",
            "Proteotypic",
            "sample",
        ],
    )
    a = paired(rows, ["sample"])
    assert a["gene"].tolist() == ["GENE"] and a["sequence"].tolist() == ["PEPTK"]
    assert np.allclose(a["sample"], [0.8])
