import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_landmark_source import protein_axes, zurich_peaks
from repeat_turnover_perturbation_mass_balance import new_pool_fraction


def test_gate_rejects_late_physical_measurement_before_reading_any_quantity():
    header = [
        "filename",
        "ProteinName",
        "Sequence",
        "decoy",
        "peak_group_rank",
        "m_score",
        "Intensity",
        "FullPeptideName",
        "Charge",
        "peptide_group_label",
    ]

    class Masked(list):
        def __getitem__(self, k):
            if k in (3, 4, 5, 6):
                raise AssertionError("A held peak or outcome was examined")
            return super().__getitem__(k)

    rows = [
        Masked(["/a/late.mzXML.gz", "1/P1", "PEPTIDEK"]),
        Masked(["/a/early.mzXML.gz", "1/P2", "PEPTIDEK"]),
    ]
    registry = {"late": (0, 1, 24), "early": (0, 1, 4)}
    assert (
        list(
            zurich_peaks(
                rows, header, registry, {4}, {"GENE1"}, {"P1": "GENE1", "P2": "GENE2"}
            )
        )
        == []
    )


def test_half_label_and_requantified_peak_are_excluded():
    cols = [
        "filename",
        "ProteinName",
        "Sequence",
        "decoy",
        "peak_group_rank",
        "m_score",
        "Intensity",
        "FullPeptideName",
        "Charge",
        "peptide_group_label",
    ]
    light = ["early.mzXML.gz", "1/P", "KK", "0", "1", "0.001", "17", "KK", "2", "g"]
    partial = [*light[:7], "K(UniMod:259)K", *light[8:]]
    dark = [*light[:7], "K(UniMod:259)K(UniMod:259)", "2", "gheavy"]
    requant = light.copy()
    requant[4] = "-1"
    values = list(
        zurich_peaks(
            [light, dark, partial, requant],
            cols,
            {"early": (0, 1, 4)},
            {4},
            None,
            {"P": "G"},
        )
    )
    assert len(values) == 2 and {v[-3] for v in values} == {"light", "heavy"}


def test_gene_enrollment_requires_two_backbones_in_both_times_and_arms():
    rows = [
        (g, s, a, r, h, 0.5)
        for g in ("A", "B")
        for s in ("S1", "S2")
        for a in range(2)
        for r in range(3)
        for h in (4, 8)
        if not (g == "B" and h == 4 and a == 1 and s == "S2")
    ]
    tab = pd.DataFrame(rows, columns=["gene", "sequence", "arm", "rep", "hour", "old"])
    ids, physical, counts = protein_axes(tab, (4, 8))
    assert (
        ids.tolist() == ["A"] and physical.shape == (1, 2, 2, 3) and np.all(counts == 2)
    )


def test_zurich_uses_four_subsequent_four_hour_intervals():
    g, addition = 0.8, 0.3
    o, n = 1.0, 0.4
    first = o / (o + n)
    o, n = g * o, g * n + addition
    later = o / (o + n)
    for _ in range(4):
        o, n = g * o, g * n + addition
    assert new_pool_fraction(first, later, g, periods=4) == pytest.approx(o / (o + n))
