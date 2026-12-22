import numpy as np
import pytest
from repeat_turnover_multichemistry_donor import fit_bank, issue, weighted_median


def test_pooled_physical_fit_weights_each_measured_gene_and_median_handles_ties():
    assert weighted_median([0.1, 0.6, 0.9], [0.25, 0.25, 0.5]) == 0.75
    assert weighted_median([0.2, 0.6, 0.9], [0.6, 0.3, 0.1]) == 0.2


def test_per_donor_fits_use_physical_identity_for_gene_with_one_observation():
    e = np.linspace(0.3, 0.95, 70)
    early = np.column_stack([e, e])
    late = np.column_stack([e**2, e**7])
    fit = np.ones(70, bool)
    fit[-2:] = False
    late[-2:] = np.nan
    early[-2:, 1] = np.nan
    early[-2:, 0] = [0.51, 0.7]
    bank, _ = fit_bank(early, late, fit, np.array(["A", "A"]), 4)
    predicted = bank["donor/power"][-2:]
    np.testing.assert_allclose(predicted, [0.51**2, 0.7**2], atol=1e-6)
    assert np.abs(predicted - bank["pooled/power"][-2:]).max() > 0.02
    assert np.isfinite(np.array(list(bank.values()))).all()


def test_never_accepts_held_labels_and_preserves_every_issued_gene():
    e = np.linspace(0.35, 0.8, 45)
    ids = np.array([f"gene{i}" for i in range(len(e))])
    a = np.zeros(len(e), bool)
    a[:32] = True
    x = np.column_stack([e, e])
    y = x**4
    y[~a] = np.nan
    summary = issue(ids, x, y, a, np.array(["a", "a"]), 6)
    assert summary["ids"].tolist() == ids[~a].tolist()
    assert summary["values"].shape == (sum(~a), len(set(summary["names"])))
    assert np.isfinite(summary["values"]).all()
    y[-1, 0] = 0.4
    with pytest.raises(ValueError, match="held"):
        issue(ids, x, y, a, np.array(["a", "a"]), 6)
