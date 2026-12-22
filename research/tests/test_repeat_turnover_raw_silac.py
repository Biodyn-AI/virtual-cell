import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_raw_silac import assign


def test_match_both_isotopes_and_remove_ambiguous_genes_and_single_peptides():
    # A has two distinct unambiguous sequences, with P2 quantified twice. C/D share one feature.
    features = [
        (2, 500, 504.0071, 60, 20, 80),
        (2, 550, 555.00413, 100, 60, 40),
        (3, 450, 453.33609, 80, 40, 60),
        (2, 400, 404.0071, 50, 5, 45),
        (2, 600, 604.0071, 75, 10, 40),
    ]
    psms = [
        (2, 500, 504.0071, 63, "A", "P1"),
        (2, 550, 555.00413, 100, "A", "P2"),
        (3, 450, 453.33609, 82, "A", "P2"),
        (2, 400, 404.0071, 50, "C", "AMB"),
        (2, 400, 404.0071, 50, "D", "DIFFERENT"),
        (2, 600, 609, 75, "A", "WRONG"),
        (2, 600, 604.0071, 76, "B", "ONLY"),
    ]
    result = assign(features, psms)
    assert result["genes"] == {"A": 0.65}
    assert result["ambiguous"] == 1 and result["peptides"] == 3
    assert np.isclose(result["per_gene"]["A"]["peptide_mad"], 0.15)


def test_held_orientations_never_form_a_ratio_during_local_calibration():
    class Hidden(float):
        def __add__(self, _):
            raise AssertionError("unissued late ratio was formed")

    features = [
        (2, 500, 504, 60, 20, 80),
        (2, 550, 555, 100, 30, 70),
        (2, 400, 404, 50, Hidden(10), Hidden(40)),
    ]
    psms = [
        (2, 500, 504, 60, "A", "P1"),
        (2, 550, 555, 100, "A", "P2"),
        (2, 400, 404, 50, "Q", "P3"),
    ]
    assert assign(features, psms, permitted={"A"}, old_is_heavy=False)["genes"] == {
        "A": 0.25
    }
