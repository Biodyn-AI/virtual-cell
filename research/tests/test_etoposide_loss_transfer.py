import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from etoposide_loss_transfer import survival_integral, predict


def test_mass_balance_recovers_reference_cell_production_with_loss():
    t = np.array([0., 1., 2., 3.])
    s = np.array([1., .9, .7, .6])
    prior = .9 * np.exp(.2 * .95)
    preds = predict(t, s, 1., 3., 1., prior)
    expected = prior * (.6/.9) * np.exp(.2*(.8+.65))
    assert preds["early_birth_and_loss"] == pytest.approx(expected)
    assert preds["arrest_and_loss"] == pytest.approx(prior*.6/.9)


def test_integrates_partial_intervals_and_rejects_extrapolation():
    t, s = np.array([0., 4.]), np.array([.8, .4])
    assert survival_integral(t, s, 1, 3) == pytest.approx(1.2)
    with pytest.raises(ValueError):
        survival_integral(t, s, 0, 5)


def test_freezing_never_requests_the_held_knockout_endpoint(monkeypatch, tmp_path):
    import etoposide_loss_transfer as transfer

    benchmark = Path(__file__).resolve().parents[1] / "results" / "death_benchmark_counts.json.gz"
    requested = []

    def observations(raw, assay, genotype, hours):
        if genotype == "KO":
            requested.extend(hours)
            assert 94 not in hours
        size = 2 if assay == "extended5a" else 3
        return {hour: np.ones(size) for hour in hours}

    fractions = (np.array([0., 96.]), np.ones((6, 2)))
    monkeypatch.setattr(transfer, "count_points", observations)
    monkeypatch.setattr(transfer, "death_series", lambda raw: {"WT": fractions, "KO": fractions})
    frozen = transfer.freeze(tmp_path, benchmark)
    assert set(requested) == {0, 45}
    assert len(frozen["cases"]["KO_45_94"]) == 3
