from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from density_titration_growth import fit_capacity, next_count, forecast_density, transfer_density


def test_exact_growth_recovers_capacity_and_interval_rates():
    seeds = np.array([100., 300., 600., 1000., 2000.])
    counts = [seeds]
    for rate in (.45, .8, 1.05):
        counts.append(next_count(counts[-1], rate, 4000))
    capacity, rates = fit_capacity(np.array(counts).T, per_interval=True)
    assert_allclose(capacity, 4000., rtol=1e-4)
    assert_allclose(rates, [.45, .8, 1.05], rtol=1e-4)


def test_held_density_and_prospective_plate_do_not_leak():
    seeds = np.array([200., 400., 800., 1600.])
    counts = [seeds]
    for rate in (.45, .8, 1.05):
        counts.append(next_count(counts[-1], rate, 4000))
    counts = np.array(counts).T
    predictions = forecast_density(seeds, counts, 1, 3, "future")
    counts[:, 3] = 1e7
    after = forecast_density(seeds, counts, 1, 3, "future")
    assert predictions == after
    current = forecast_density(seeds, counts, 1, 3, "concurrent")
    counts[1, 3] = 7
    assert current == forecast_density(seeds, counts, 1, 3, "concurrent")


def test_transport_of_fold_and_capacity_under_count_scale():
    seeds = np.array([200., 400., 800., 1600.])
    counts = [seeds]
    for rate in (.55, .75, .9, .5):
        counts.append(next_count(counts[-1], rate, 3000))
    ref = np.array(counts).T
    row = transfer_density(ref, .2 * seeds, start=0)
    assert_allclose(row["density_interval_scaled"], .2*ref[:,3], rtol=1e-4)
    assert_allclose(row["same_density_reference"], .2*ref[:,3], rtol=1e-6)


def test_source_freeze_rejects_endpoint_and_preserves_curve_order():
    from density_titration_benchmark import freeze
    import pytest
    with pytest.raises(ValueError, match="pre-exposure"):
        freeze({"seeds":[1,2]}, {"seeds":[1,2], "measurement":"endpoint"})
