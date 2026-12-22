import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from repeat_turnover_sparse_maxquant import project_rows


def test_only_time_six_direct_and_envelope_evidence_from_unique_clean_genes():
    header = [
        "Sequence",
        "Gene names",
        "Unique (Groups)",
        "Reverse",
        "Potential contaminant",
        "Ratio H/M sample",
        "Intensity M sample",
        "Intensity H sample",
        "Ratio H/M 24h",
    ]
    base = ["PEPTIDEK", "GeneAB", "yes", "", "", "3", "7", "3", "999"]
    clean = project_rows(header, [base], ["Ratio H/M sample"])
    assert clean["gene"].tolist() == ["GENEAB"]
    assert clean["physical"].tolist() == [0]
    assert clean["direct"].tolist() == [0.25]
    assert clean["envelope"].tolist() == [0.7]
    outside = [base[:3] + ["+", ""] + base[5:], base[:1] + ["A;B"] + base[2:]]
    assert len(project_rows(header, outside, ["Ratio H/M sample"])["direct"]) == 0
    one = base.copy()
    one[5:8] = ["0", "", "2"]
    missing = project_rows(header, [one], ["Ratio H/M sample"])
    assert np.isnan(missing["direct"][0]) and np.isnan(missing["envelope"][0])
    assert np.isnan(missing["old"][0]) and missing["new"][0] == 2
