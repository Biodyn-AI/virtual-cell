import numpy as np
import pandas as pd
from repeat_drug_dose_replication_data import normalize_plate
from repeat_drug_dose_robust import robust_states


def test_plate_background_uses_only_blanks_and_carrier():
    row = pd.DataFrame(
        {
            "TAG": ["B"] * 3 + ["NC-1"] * 3 + ["L2-D1-S", "L2-D1-C"],
            "INTENSITY": [10, 11, 9, 108, 110, 112, 60, 902],
            "DRUG_ID": [0] * 6 + [113, 113],
            "CONC": [np.nan] * 6 + [0.2, 0.2],
            "COSMIC_ID": [12] * 8,
            "CELL_LINE_NAME": ["T"] * 8,
        }
    )
    out = normalize_plate(row, {113: "key"})
    assert len(out) == 1
    assert np.isclose(out.iloc[0].viability, 0.5)


def test_heavy_tailed_curve_stays_finite_when_one_probe_is_extreme():
    t = np.array([[0, 0.25, 0.5, 0.75, 1]] * 2)
    u = np.array([[1, 0.95, 0.1, 0.05], [1, 0.95, 30, 0.05]])
    state, lw = robust_states(t, u, 0.08)
    assert np.isfinite(lw).all()
    assert np.max(np.abs(state)) < 3


def test_new_site_assembler_masks_only_central_dose(tmp_path):
    from repeat_drug_dose_replication_data import make_inputs

    grid = [0.003, 0.01, 0.03, 0.1, 0.3]
    rows = {
        s: pd.DataFrame(
            [
                (person, "compound", dose, offset + i / 10)
                for person, offset in [(s + "-hist", 0.2), (s + "-held", 0.3)]
                for i, dose in enumerate(grid)
            ],
            columns=["family", "drug", "dose", "viability"],
        )
        for s in ("A", "B")
    }
    assigned = {s: ({s + "-hist"}, {s + "-held"}) for s in rows}
    make_inputs(tmp_path, rows, assigned, ("A", "B"), 1, 1)
    with np.load(tmp_path / "inputs.npz") as x:
        held = ~x["training"]
        assert np.isnan(x["target_train"][held]).all()
        np.testing.assert_allclose(x["target_train"][~held], [0.4, 0.4])
        np.testing.assert_allclose(x["neighbors"][held], [[0.3, 0.4, 0.6, 0.7]] * 2)
