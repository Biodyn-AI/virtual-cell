import math
import pytest

from vhcell.metabolite_fold_normalization import compare_fold_scales


def test_shared_scale_cancels_in_ratios_and_is_recovered_by_l1():
    predicted = {'ATP':2., 'FBP':3., 'Lactate':1.}
    measured = {n:7.*x for n,x in predicted.items()}
    answer = compare_fold_scales(measured, predicted, 'ATP')
    assert answer['best_shared_factor_for_mae'] == pytest.approx(7.)
    assert answer['minimum_mae_log2'] == pytest.approx(0., abs=1e-14)
    assert answer['minimum_worst_multiplicative_error'] == pytest.approx(1.)
    assert list(answer['anchored_error_log2'].values()) == pytest.approx([0.,0.,0.])


def test_extremes_define_the_best_possible_worst_error():
    measured = {'ATP':1., 'FBP':8., 'ADP':0.5}
    answer = compare_fold_scales(measured, dict.fromkeys(measured,1.), 'ATP')
    assert answer['best_shared_factor_for_mae'] == 1.
    assert answer['minimum_worst_multiplicative_error'] == 4.
    assert answer['anchored_error_log2'] == {'ATP':0.,'FBP':3.,'ADP':-1.}
    scaled = compare_fold_scales({n:v*2 for n,v in measured.items()},dict.fromkeys(measured,1.),'ATP')
    assert scaled['anchored_error_log2'] == answer['anchored_error_log2']


@pytest.mark.parametrize('observed,predicted,anchor', [
    ({'A':1}, {'B':1}, 'A'), ({'A':1}, {'A':0}, 'A'),
    ({'A':math.inf}, {'A':1}, 'A'), ({'A':1}, {'A':1}, 'B')])
def test_invalid_fold_mapping(observed,predicted,anchor):
    with pytest.raises(ValueError):
        compare_fold_scales(observed,predicted,anchor)
