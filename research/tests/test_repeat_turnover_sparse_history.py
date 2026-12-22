import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_history import backbone, collapse, single_parent


def test_only_resolved_single_gene_peptides_and_modified_backbones():
    mapping = {"NP_1": "A", "NP_2": "A", "NP_3": "B"}
    reference = "gi|5|ref|NP_1.2| x;gi|6|ref|NP_2.1| y"
    assert single_parent(reference, mapping) == "A"
    assert single_parent(reference + ";gi|7|ref|NP_3.1| z", mapping) == ""
    assert single_parent(reference + ";gi|8|ref|NP_4.1| z", mapping) == ""
    assert backbone("K.FT(ph)Y(ox)S.-") == "FTYS"
    assert backbone("_(ac)DEQKR_") == "DEQKR"
    assert backbone("ST?R") == ""


def test_distinct_backbone_and_physical_series_and_cross_gene_exclusion():
    observations = [
        ("A", "PEPK", 0, 0.6),
        ("A", "PEPK", 0, 0.8),
        ("A", "PEPK", 1, 0.2),
        ("A", "AMBIG", 0, 0.4),
        ("B", "AMBIG", 1, 0.5),
    ]
    clean = collapse(observations)
    assert list(clean["sequence"]) == ["PEPK", "PEPK"]
    assert clean["physical"].tolist() == [0, 1]
    assert clean["direct"].round(3).tolist() == [0.7, 0.2]
