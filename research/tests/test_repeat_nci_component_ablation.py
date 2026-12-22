import numpy as np
from repeat_nci_component_ablation import monotone_signal, component_inputs


def test_unsorted_doses_remain_in_physical_order():
    curves = np.array([9, 8, 9, 8, 8, 9])
    dose = np.array([2, 0, 0, 1, 2, 1])
    y = np.array([0.0, 2.0, 1.0, 3.0, 1.0, 3.0])
    v = monotone_signal(curves, dose, y)
    np.testing.assert_array_equal(v, [0.0, 2.5, 2.0, 2.5, 1.0, 2.0])


def test_no_peer_design_does_not_consume_donor_fields():
    names = [
        "dose_index",
        "previous_growth",
        "unshrunk_rate",
        "equal_peer_growth",
        "equal_peer_rate",
        "peer_growth",
        "peer_cell_count",
        "own_weight_ratio",
        "shrunk_blend",
        "monotone_shrunk_blend",
    ]
    q = np.array(
        [[i, 2 - i, 4 - i, 30 + i, 40 + i, 80, 5, 0.3, 36, 35] for i in range(3)], float
    )
    curve = np.ones(3, int)
    x, anchor, blend, fields = component_inputs(q, names, curve, 84, "without_peers")
    np.testing.assert_array_equal(anchor, [3.0, 2.0, 1.0])
    np.testing.assert_array_equal(anchor, blend)
    x2, anchor2, _, f = component_inputs(
        q + np.array([0, 0, 0, 10, 10, 10, 10, 10, 10, 10]),
        names,
        curve,
        84,
        "without_peers",
    )
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(anchor, anchor2)
    assert not any("peer" in n or "weight" in n for n in fields)
