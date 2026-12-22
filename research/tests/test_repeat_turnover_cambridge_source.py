import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_cambridge_source import paired_rows


def peptide_row():
    return {
        "Sequence": "QQQQQQK",
        "Master Protein Descriptions": "Protein OS=Homo sapiens GN=GENE PE=1",
        "Master Protein Accessions": "P00001",
        "Confidence": "High",
        "PSM Ambiguity": "Unambiguous",
        "Number of Protein Groups": 1,
        "Qvality q-value": 0.001,
        "Contaminant": False,
        "Quan Info": "",
        "Found in Sample in S2 F2 Light Sample": "High",
        "Found in Sample in S44 F2 Heavy Sample": "Peak Found",
        "Abundance F2 Light Sample": 80.0,
        "Abundance F2 Heavy Sample": 20.0,
    }


def test_native_channel_gate_and_unadjusted_fraction():
    base = peptide_row()
    changes = [
        {"Quan Info": "Redundant"},
        {"Contaminant": True},
        {"Qvality q-value": 0.05},
        {"Found in Sample in S44 F2 Heavy Sample": "Not Found"},
        {"Found in Sample in S2 F2 Light Sample": "Peak Found"},
        {"PSM Ambiguity": "Ambiguous"},
        {"Abundance F2 Light Sample": 0.0},
        {"Master Protein Accessions": "P00001;P00002"},
    ]
    accepted = paired_rows(pd.DataFrame([base, *[base | d for d in changes]]), 2)
    assert accepted[["gene", "sequence", "old"]].to_dict("records") == [
        {"gene": "GENE", "sequence": "QQQQQQK", "old": 0.8}
    ]
    with pytest.raises(ValueError):
        paired_rows(pd.DataFrame([base]), 3)
