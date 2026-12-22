import numpy as np

from repeat_turnover_transfer37_kumo_replay import physical_call


def test_call_signature_distinguishes_numeric_targets_order_and_selector():
    x = np.arange(6, dtype=float).reshape(3, 2)
    y = np.arange(3, dtype=float)
    q = x[:2]
    base = physical_call(x, y, q, "kumo_medium")
    assert base == physical_call(x.copy(order="F"), y, q, "kumo_medium")
    assert base != physical_call(x, y[::-1], q, "kumo_medium")
    assert base != physical_call(x, y, q[::-1], "kumo_medium")
    assert base != physical_call(x, y, q, "kumo_large")

