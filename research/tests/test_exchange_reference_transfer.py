from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_exact_replicate_growth_is_preserved_without_new_measurements():
    from exchange_reference_transfer import early_curves
    times = np.array([0., 1., 2., 3., 4.])
    coords = np.expm1(times * .12) / .12
    initial = np.array([1., 3., 2.])
    rates = np.array([.1, .2, .3])
    curves = initial[:, None] + rates[:, None] * coords
    got = early_curves(curves[:, :3], times, .12)
    assert got["replicate_shrinkage"] == pytest.approx(curves[:, 3:])


def test_reference_activity_recovers_trend_in_nutrients_with_separate_offsets():
    from exchange_reference_transfer import forecasts
    times = np.arange(5.)
    src = np.array([1., 2., 4., 8.])[:, None, None] * (1 + times[None, None, :] / 5)
    src = np.tile(src, (1, 3, 1))
    treated = (3 + src * 1.4)[:, :, :3]
    predicted, activity, n = forecasts(treated, src, times, 0)
    assert n == 4
    assert activity == pytest.approx(1.4)
    assert predicted["exchange_scale"] == pytest.approx(3 + 1.4 * src[:, :, 3:])


def test_no_reference_trend_falls_back_to_unit_activity_and_never_needs_target_future():
    from exchange_reference_transfer import forecasts
    times = [2, 4, 6, 9, 14]
    reference = np.ones((2, 2, 5))
    curves = np.ones((2, 2, 3)) * 2
    got, activity, eligible = forecasts(curves, reference, times, 0)
    assert eligible == 0
    assert activity == 1
    assert np.allclose(got["exchange_scale"], 2)
    with pytest.raises(ValueError):
        forecasts(reference, reference, times, 0)


def test_fitting_excludes_receiver_and_supports_an_exact_donor_solution():
    from exchange_reference_transfer import learn_mixture
    truth = {"A": np.array([[[1., 2.]]]), "B": np.array([[[6., 15.]]])}
    raw = {k: {"wrong": np.ones_like(v) * 10, "right": v.copy()} for k,v in truth.items()}
    raw["B"]["right"][:] = -100
    got = learn_mixture(raw, truth, ["A"], ["wrong", "right"])
    assert got == pytest.approx([0., 1.])
