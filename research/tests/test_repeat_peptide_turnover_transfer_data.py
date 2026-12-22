import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_peptide_turnover_transfer_data import collapse, mapped_prior


def test_collapse_replicate_charge_states_before_equal_voting_and_time_conversion():
    archive = {
        "gene": np.array(["A", "A", "A", "B"]),
        "sequence": np.array(["AAK", "AAK", "GGK", "SSA"]),
        "old": np.array([0.50, 0.90, 0.10, 1.20]),
    }
    tab = collapse(archive, {"A", "B"}, 7.5)
    assert list(tab["sequence"]) == ["AAK", "GGK", "SSA"]
    np.testing.assert_allclose(tab["q6"], np.array([0.7, 0.1, 1.0]) ** 0.8)
    np.testing.assert_allclose(tab["raw"], [0.7, 0.1, 1.2])
    with pytest.raises(ValueError):
        collapse(archive, {"A", "B"}, 0)


def test_historical_sequence_must_match_the_same_gene_and_support_is_explicit():
    tab = {
        "gene": np.array(["A", "A", "B", "C"]),
        "sequence": np.array(["AAK", "ZZK", "AAK", "SSK"]),
    }
    src = {
        "gene": np.array(["A", "A", "B"]),
        "sequence": np.array(["AAK", "CCK", "GGK"]),
        "old6": np.array([0.8, 0.7, 0.5]),
        "old24": np.array([0.55, 0.45, 0.25]),
    }
    d = mapped_prior(tab, src)
    np.testing.assert_allclose(d["matching_sequence_old24"], [0.55, 0.45, 0.45, 0.45])
    np.testing.assert_allclose(d["matching_gene_old24"], [0.5, 0.5, 0.25, 0.45])
    np.testing.assert_equal(d["sequence_observed"], [1, 0, 0, 0])
    np.testing.assert_equal(d["gene_observed"], [1, 1, 1, 0])
