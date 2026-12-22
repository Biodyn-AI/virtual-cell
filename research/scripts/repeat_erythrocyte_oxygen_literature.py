"""Externally trained 2025 oxygen-binding equations from Grigorian et al."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit


def clinical_curves(gases):
    """The original 37°C estimator with COHb, MetHb and fetal Hb fixed to zero."""
    oxygen, carbon, ph = np.asarray(gases).T
    p, co2 = oxygen * 0.133322368, carbon * 0.133322368
    temperature = 37.0
    # Fold expressions are transcribed from the published clinical Table 3.
    # The executable release and main text give alternative expressions for
    # folds 1 and 10. Keep both alongside the tabulated coefficients.
    multipliers = {
        "table_01": (0.3045, -0.0660, 0.0292),
        "table_02": (0.3357, -0.0724, 0.0289),
        "table_04": (0.3397, -0.0730, 0.0290),
        "table_05": (0.3129, -0.0677, 0.0288),
        "table_06": (0.2677, -0.0589, 0.0294),
        "table_08": (0.0999, -0.0238, 0.02382),
        "table_09": (0.2979, -0.0648, 0.0295),
        "notebook_01": (0.30447, -0.00604, 0.02916),
    }
    shifts = {
        name: kph * ph + kt * temperature + kp * p
        for name, (kph, kt, kp) in multipliers.items()
    }
    shifts.update(
        {
            "base": np.zeros_like(p),
            "table_03": 0.0405 * ph - 0.0075 * p * temperature - 0.1291,
            "table_07": 0.3216 * ph - 0.0641 * temperature + 0.0009 * p**2,
            "table_10": 0.03346 * p * ph - 0.0059 * p * temperature - 0.1786,
            "text_10": 0.03346 * p * ph - 0.00592 * p * temperature - 0.1786,
        }
    )
    base = -0.88 * (ph - 7.4) + 0.048 * np.log(co2 / 5.33)
    curves = {}
    for name, shift in shifts.items():
        a = base + shift
        centered = np.log(p / 7) - a
        curves[name] = 100 * expit(
            logit(0.867) + centered + (3.5 + a) * np.tanh(0.5342857 * centered)
        )
    held_folds = np.stack([curves[f"table_{i:02d}"] for i in range(1, 11)])
    curves["fold_mean"] = held_folds.mean(axis=0)
    curves["fold_median"] = np.median(held_folds, axis=0)
    return curves


def estimates(current, reference=None, observed=None):
    forecast = clinical_curves(current)
    if reference is None:
        return {f"ucl_2025/{name}": v for name, v in forecast.items()}
    at_reference = clinical_curves(reference)
    # The same reference-free predictions enter the full clinical cohort and
    # are joined to paired subjects by the registered no-reference adapter.
    return {
        f"ucl_2025/{name}/reference_{weight}": np.clip(
            v + weight * (observed - at_reference[name]), 0, 100
        )
        for name, v in forecast.items()
        for weight in (0.25, 0.5, 1.0)
    }


def issue(model, source):
    import pandas as pd
    from repeat_erythrocyte_oxygen_experiment import (
        historical_frame,
        inputs,
        receiving_frame,
    )

    observed = pd.read_csv(
        model / "development/observed.csv", dtype={"person": str, "original": str}
    )
    historical = {}
    for domain in ("conditional", "uncalibrated"):
        history = historical_frame(observed, domain)
        predictions = estimates(*inputs(history))
        # Fixed, previously published functions were never fitted to these historical patients.
        errors = pd.DataFrame(
            {k: np.abs(v - history.so2.to_numpy()) for k, v in predictions.items()}
        )
        errors["cohort"] = history.cohort.to_numpy()
        errors["person"] = history.person.fillna(history.id).to_numpy()
        summaries = errors.groupby(["cohort", "person"]).mean().groupby("cohort").mean()
        historical[domain] = summaries.to_dict(orient="index")
        receiving = receiving_frame(source, domain)
        with np.load(
            model / "parts" / f"{domain}_inputs.npz", allow_pickle=False
        ) as data:
            np.testing.assert_array_equal(receiving.id.to_numpy(str), data["ids"])
            np.testing.assert_allclose(
                inputs(receiving)[0], data["test_X"][:, :3], atol=1e-12, rtol=0
            )
        predictions = estimates(*inputs(receiving))
        names = sorted(predictions)
        values = np.stack([predictions[n] for n in names])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite published oxygen prediction")
        path = model / "published_ucl" / f"{domain}_curves.npz"
        with path.with_suffix(".partial").open("wb") as stream:
            np.savez_compressed(
                stream,
                ids=receiving.id.to_numpy(str),
                names=np.asarray(names),
                values=values,
            )
        path.with_suffix(".partial").replace(path)
    (model / "published_ucl" / "historical.json").write_text(
        json.dumps(historical, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("source", type=Path)
    issue(**vars(cli.parse_args()))
