import numpy as np
from repeat_erythrocyte_dpg_readout import blend, population_rate, select


def test_training_population_weighs_studies_equally_regardless_of_unit_count():
    one = np.array([[0, 7, 14, 0.3, 0.25]])
    many = np.tile([[0, 7, 14, 0.3, 1.0]], (80, 1))
    np.testing.assert_allclose(population_rate({"a": one, "b": many}), np.log(0.5) / 7)


def test_partial_pooling_uses_log_scale_and_each_observed_horizon():
    np.testing.assert_allclose(
        blend(np.array([0.25, 0.25]), np.array([7, 14]), np.log(0.25) / 7, 0.5),
        [0.25, 0.125],
    )


def test_leave_source_out_selection_prefers_physics_in_exact_ties():
    rows = np.array([[0, 7, 14, 1.0, 1.0]])
    panels = {"a": rows, "b": rows}
    raw = {s: {k: np.ones(1) for k in (0, 1)} for s in panels}
    assert select(panels, raw)[0] == (1, 1)
