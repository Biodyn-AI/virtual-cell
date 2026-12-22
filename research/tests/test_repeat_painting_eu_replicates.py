"""Replicated wells must stay grouped and held values must be inaccessible at fit time."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_eu_replicates import (
    layout_panel,
    collapse,
    stack,
    evaluate_components,
)


def fixture():
    rng = np.random.default_rng(42)
    n = 12
    p = 4
    anc = np.arange(n) < 8
    coords = rng.random((1, n, 2))
    y = rng.normal(size=(p, n, 16))
    y[:, ~anc] = np.nan
    return {
        "ids": np.array([f"E{i}" for i in range(n)]),
        "anchor": anc,
        "profile21": rng.normal(size=(p, n, 16)),
        "profile22": y,
        "nuclei22": rng.normal(size=(p, n, 8)),
        "coords22": np.repeat(coords, p, 0),
        "plates22": np.array([f"IMTM_B1_R{i}" for i in range(p)]),
        "batches22": np.array([f"R{i}" for i in range(p)]),
    }


def test_complete_wells_are_paired_and_mean_estimator_matches():
    z = fixture()
    rows, means, cal, held = layout_panel(z, "22")
    assert cal.sum() == 8 and held.sum() == 4 and len(rows["chemical"]) == 48
    np.testing.assert_allclose(
        collapse(rows["body"], rows["chemical"], len(cal))[cal], means["body"][cal]
    )
    assert np.all(
        rows["body"][z["anchor"][rows["chemical"]]]
        == z["profile22"][:, cal, :8].reshape(-1, 8)
    )


def test_held_body_never_enters():
    z = fixture()
    z["profile22"][0, -1, 0] = 2.0
    with pytest.raises(ValueError, match="Held"):
        layout_panel(z, "22")


def test_unseen_technical_run_uses_training_only_pooled_effects():
    z = fixture()
    rows, means, cal, held = layout_panel(z, "22")
    rows["replicate"][held[rows["chemical"]]] = "R9"
    out = evaluate_components(rows, means, cal, held)
    for k in ("pooled_ridge", "mixed_slopes", "both_spatial"):
        np.testing.assert_array_equal(out["separate_" + k], out["well_" + k])


def test_outcome_weights_selected_on_training_and_apply_to_distinct_queries():
    y = np.array([[0.0, 2.0], [1.0, 4.0], [3.0, 5.0]])
    trained = {"one": y, "bad": y + 3.0}
    query = {"one": y + 7.0, "bad": y - 10.0}
    np.testing.assert_allclose(stack(trained, query, y), y + 7.0, atol=1e-8)
