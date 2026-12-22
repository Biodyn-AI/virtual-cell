from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_capacity_uses_measured_leak_and_ignores_the_targets_of_future_donors():
    from repeat_respiratory_capacity_model import capacity_physics

    f = pd.DataFrame(
        {
            "date": ["d" + str(i) for i in range(10)],
            "plate": ["p" + str(i) for i in range(10)],
            "donor": ["a", "b"] * 5,
            "culture": ["c"] * 10,
        }
    )
    b = np.tile([10.0, 30.0], 5)
    l = np.array([5, 12, 15, 4, 8, 7, 3, 14, 9, 13.0], float)
    ex = pd.DataFrame(
        {
            "center": b,
            "leak_center": l,
            "deviation": np.zeros(10),
            "leak_deviation": np.zeros(10),
        }
    )
    y = 2 * b + 3 * l + 6
    train = np.arange(8)
    query = np.array([8, 9])
    y2 = y.copy()
    y2[query] = 1e9
    a = capacity_physics(f, ex, y, train, query)
    z = capacity_physics(f, ex, y2, train, query)
    np.testing.assert_allclose(a["two_phase"], y[query], atol=0.01)
    assert np.abs(a["basal_only"] - y[query]).mean() > 1
    for k in a:
        np.testing.assert_array_equal(a[k], z[k])


def test_full_capacity_and_counterfactual_forecasts_use_the_same_global_weights():
    from repeat_respiratory_capacity_score import combine, COMPONENTS, NOMINEE, ABLATION

    full = {k: np.array([i + 1.0]) for i, k in enumerate(COMPONENTS)}
    full["physiology/basal_only"] = np.array([6.0])
    reduced = {COMPONENTS[1]: np.array([10.0]), COMPONENTS[2]: np.array([14.0])}
    out = combine(full, reduced, np.array([0.25, 0.25, 0.5]))
    np.testing.assert_array_equal(out[NOMINEE], [2.25])
    np.testing.assert_array_equal(out[ABLATION], [11.0])


def test_six_reading_store_loads_without_pickle_at_the_public_model_entry_point(
    tmp_path,
):
    from repeat_respiratory_capacity_model import prepare_capacity
    from repeat_fibroblast_respiration_fit import run

    site = tmp_path / "Munich"
    site.mkdir()
    rows = []
    targets = []
    for j in range(12):
        for k in range(12):
            base = 15 + 1.3 * k + 0.7 * j
            leak = 3 + (k % 4) + 0.9 * (j % 3)
            ident = f"p{j}/A{k+1:02}"
            rows.append(
                dict(
                    well_id=ident,
                    lab="Munich",
                    donor="d" + str(k % 2),
                    date=f"202510{j+1:02}",
                    plate="p" + str(j),
                    well=f"A{k+1:02}",
                    culture="c" + str(k % 2),
                    condition="control",
                    role="calibration" if j < 8 else "held",
                    basal0=base - 0.5,
                    basal1=base,
                    basal2=base + 0.8,
                    leak0=leak + 1,
                    leak1=leak,
                    leak2=leak - 0.5,
                )
            )
            if j < 8:
                targets.append(dict(well_id=ident, response=1.5 * base + 0.3 * leak))
    pd.DataFrame(rows).to_csv(site / "early.csv", index=False)
    pd.DataFrame(targets).to_csv(site / "calibration.csv", index=False)
    prepare_capacity(tmp_path, "Munich")
    run(tmp_path, "Munich", "classical", None)
    with np.load(tmp_path / "models/Munich_classical.npz") as bank:
        assert len(bank["values"]) == 48 and len(bank["oof"]) == 96
        assert np.isfinite(bank["values"]).all()


def test_published_capacity_prior_transfers_a_common_cell_amount_and_retains_signed_cases():
    from repeat_respiratory_capacity_prior import predict_prior

    f = pd.DataFrame(
        [[50, 50, 50, 20, 20, 20], [100, 100, 100, 40, 40, 40], [-2, -1, -1, 0, 0, 0]],
        columns=["basal0", "basal1", "basal2", "leak0", "leak1", "leak2"],
    )
    d = predict_prior(f, log2_samples=9)
    for name, value in d.items():
        assert value[0] > 0
        np.testing.assert_allclose(value[1], 2 * value[0], rtol=1e-10)
    np.testing.assert_allclose(d["ordered_two_phase"][-1], -np.exp(1.26 - 0.75))
