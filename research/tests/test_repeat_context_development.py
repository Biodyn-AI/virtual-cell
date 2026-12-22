import numpy as np
import pytest

from scripts.repeat_context_development import comparisons, transfer


def test_transfer_only_learns_from_other_cohort():
    by_site = {'A': np.array([[[1.,0.],[0.,3.]],[[1.,0.],[0.,3.]]]),
               'B': np.array([[[3.,0.],[0.,1.]],[[3.,0.],[0.,1.]]])}
    weights, losses = transfer(by_site,'A')
    np.testing.assert_allclose(weights, [.25,.75], atol=1e-6)
    np.testing.assert_allclose(losses, [1.75,1.75], atol=1e-6)
    by_site['A'] *= 10
    np.testing.assert_allclose(transfer(by_site,'A')[0],weights)
    with pytest.raises(ValueError):
        transfer({'A':by_site['A']},'A')


def test_paired_contrasts_do_not_change_units_or_select_rival():
    field = dict(context=np.array([1.,2.,3.]), baseline=np.array([2.,3.,4.]),
                 other=np.array([2.,2.,2.]))
    report = comparisons(field,'context')
    assert set(report)=={'baseline','other'}
    np.testing.assert_allclose(report['baseline']['interval95'],[1.,1.])
    assert report['baseline']['gain'] == 1.
    assert report['baseline']['donors_improved'] == 3
    assert report['other']['gain'] == 0.
    assert report['other']['donors_improved'] == 1
    assert report['other']['interval95'][0] < 0 < report['other']['interval95'][1]
