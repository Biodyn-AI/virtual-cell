from math import nan

import pytest

from vhcell.islet_static_transfer import predict_mean_perifusion_insulin_fold_log2


def test_response_has_half_basal_and_quarter_static_dependence():
    wells = [(1., 4.), (2., 8.), (4., 16.)]
    reference = predict_mean_perifusion_insulin_fold_log2(
        wells_2p8_to_16p7=wells, dynamic_basal=5., reference_basal=5.
    )
    assert reference == pytest.approx(1.8709303938056845)
    assert predict_mean_perifusion_insulin_fold_log2(
        wells_2p8_to_16p7=[(3*a, 12*b) for a, b in wells],
        dynamic_basal=20., reference_basal=5.
    ) == pytest.approx(reference - .5)
    assert predict_mean_perifusion_insulin_fold_log2(
        wells_2p8_to_16p7=list(reversed(wells)), dynamic_basal=500., reference_basal=500.
    ) == pytest.approx(reference)


@pytest.mark.parametrize(('wells','basal','reference'), [
    ([(1.,2.)]*2, 1., 1.), ([(1.,0.)]*3, 1., 1.), ([(1.,2.)]*3, nan, 1.),
    ([(1.,2.)]*3, 0., 1.), ([(1.,2.)]*3, 1., -1.),
])
def test_response_requires_three_wells_and_finite_positive_basal(wells, basal, reference):
    with pytest.raises(ValueError):
        predict_mean_perifusion_insulin_fold_log2(
            wells_2p8_to_16p7=wells, dynamic_basal=basal, reference_basal=reference
        )
