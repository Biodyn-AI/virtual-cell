import csv
import io

import numpy as np
import pytest

from repeat_rna_selected_rate import main, selected_rate_forecast
from repeat_rna_three_clock import kinetic_field


def example_panel():
    rng = np.random.default_rng(126)
    depths = rng.integers(100, 1000, (60, 3))
    rates = np.geomspace(.04, .8, len(depths))
    fractions = .4 * np.exp(-rates[:, None] * np.array([0., 2., 4.]))
    counts = np.stack((rng.binomial(depths, fractions), depths), axis=-1)
    return counts, rates, np.full(len(depths), 2), np.arange(len(depths)) % 3


def test_selected_route_reproduces_the_original_forecast_and_row_order():
    counts, rates, support, folds = example_panel()
    full, _ = kinetic_field(counts, rates, support, folds, 2.)
    expected = full["shared_rate/cap640/width0.35/median"]
    actual = selected_rate_forecast(counts, rates, support, folds, 2.)
    np.testing.assert_array_equal(actual, expected)


def test_insufficient_reference_genes_are_reported():
    counts, rates, support, folds = example_panel()
    with pytest.raises(ValueError, match="20"):
        selected_rate_forecast(counts, rates, support - 1, folds, 2.)


def test_file_entry_point_preserves_identifiers(tmp_path, capsys):
    counts, rates, support, folds = example_panel()
    ids = np.array([f"gene-{i}" for i in range(len(rates))])
    packet = tmp_path / "input.npz"
    np.savez(packet, genes=ids, example=counts, rate=rates, support=support, fold=folds)
    main([str(packet), "--counts-key", "example", "--step-hours", "2"])
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [row["gene_id"] for row in rows] == ids.tolist()
    np.testing.assert_array_equal([float(row["predicted_fraction"]) for row in rows],
                                  selected_rate_forecast(counts, rates, support, folds, 2.))


def test_actual_hours_reproduce_original_and_extend_to_two_later_horizons():
    counts, rates, support, folds = example_panel()
    legacy = selected_rate_forecast(counts, rates, support, folds, 2.)
    def at(second, future):
        return selected_rate_forecast(counts, rates, support, folds, 2.,
                                      second_hour=second, target_hour=future)
    np.testing.assert_array_equal(at(4., 8.), legacy)
    assert np.all(at(3., 6.) >= at(3., 12.))
    assert np.any(np.abs(at(3., 6.) - at(4., 6.)) > 1e-4)
    for second, target in [(2., 8.), (4., 4.), (3., float("nan"))]:
        with pytest.raises(ValueError, match="hours"):
            at(second, target)


def test_irregular_input_times_fit_a_known_exponential():
    from repeat_rna_three_clock import assay_fit
    rates = np.linspace(.05, .2, 60)
    times = np.array([0., 1., 3.5])
    total = np.full((len(rates), 3), 1_000_000)
    labeled = np.rint(.6 * total * np.exp(-1.7 * rates[:, None] * times))
    counts = np.stack((labeled, total), axis=-1)
    scale, *_ = assay_fit(counts, rates, 1., instant=True, second_hour=3.5)
    assert scale == pytest.approx(1.7, rel=1e-5)


def test_full_field_respects_the_actual_horizon_for_simple_and_kinetic_methods():
    counts, rates, support, folds = example_panel()
    field, _ = kinetic_field(counts, rates, support, folds, 2., second_hour=3., target_hour=6.)
    p = (counts[..., 0] + .5) / (counts[..., 1] + 1.)
    expected = p[:, 2] + 3 * (p[:, 2] - p[:, 1])
    np.testing.assert_allclose(field["early/recent_linear"], np.clip(expected, 0, 1))
    np.testing.assert_array_equal(field["shared_rate/cap640/width0.35/median"],
                                  selected_rate_forecast(counts, rates, support, folds, 2.,
                                                         second_hour=3., target_hour=6.))
