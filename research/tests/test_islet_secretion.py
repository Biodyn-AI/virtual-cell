import pytest

from vhcell.islet_secretion import predict_potassium_peak_log2


def test_constant_release_recovers_source_intercept():
    for source, intercept in [('Vancouver', .5764278890084924), ('Nashville', .5711003805072465)]:
        assert predict_potassium_peak_log2([0,10,20,30], [2]*4, 2, trained_on=source) == pytest.approx(intercept)


def test_unit_invariance_and_changed_curve():
    times=[0,5,10,20,30]
    release=[10,20,40,25,30]
    estimate=predict_potassium_peak_log2(times,release,5,trained_on='Nashville')
    assert estimate==pytest.approx(predict_potassium_peak_log2(times,[z*3 for z in release],15,trained_on='Nashville'))
    assert estimate>2


@pytest.mark.parametrize('times,release,basal,source', [
    ([0,10,20], [1]*3, 1, 'Nashville'),
    ([0,10,10,30], [1]*4, 1, 'Nashville'),
    ([0,20,30], [1]*3, 1, 'Vancouver'),
    ([0,10,20,30], [0,1,1,1], 1, 'Nashville'),
    ([0,10,20,30], [1]*4, 0, 'Vancouver'),
    ([0,10,20,30], [1,float('nan'),1,1], 1, 'Vancouver'),
    ([0,10,20,30], [1]*4, 1, 'Other'),
])
def test_unusable_assay_inputs(times,release,basal,source):
    with pytest.raises(ValueError):
        predict_potassium_peak_log2(times,release,basal,trained_on=source)
