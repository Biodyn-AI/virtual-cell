import pytest

from vhcell.islet_washout import predict_insulin_washout, predict_quarter_retained


def test_quarter_rule_uses_stimulated_elevation():
    assert predict_quarter_retained(2, 10) == 4
    assert predict_quarter_retained(10, 2) == 8


def test_constant_fraction_history_transfers_in_native_units():
    source=[([2,10,10,10,6],4),([1,5,5,5,4],2)]
    queries=[[3,15,15,15,9],[4,20,20,20,16]]
    assert predict_insulin_washout(source,queries)==pytest.approx([6,8])
    assert predict_insulin_washout(source,queries[::-1])==pytest.approx([8,6])


def test_ineligible_calibration_and_undefined_scaling():
    with pytest.raises(ValueError):
        predict_insulin_washout([([3,3,3,3,3],3)],[[2,4,4,4,3]])
    with pytest.raises(ValueError):
        predict_insulin_washout([([2,8,8,8,5],4)],[[0,0,0,0,0]])
