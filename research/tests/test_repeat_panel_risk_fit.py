import numpy as np
import pytest

from scripts import repeat_panel_risk_fit as fit
from scripts import repeat_panel_risk as risk


def test_generated_losses_are_exact():
    rng = np.random.default_rng(128)
    z = rng.normal(size=(11, 6, 29))
    z[..., 0] = 1.
    params = {name: rng.normal(size=(len(risk.columns(name, z)), 5)) for name in risk.ARMS}
    bank = np.sort(rng.uniform(size=(5, 11, 6, 64)), axis=-1).astype('f')
    y = rng.poisson(3, (11, 6))
    cdf, methods, loss = fit.apply(z, bank, y, params)
    assert cdf.shape == (11, 11, 6, 64) and len(methods) == 146
    assert methods[-1] == 'risk'
    for name in ('risk', 'evidence', '25:kumo+adaptive', 'sparse+observed', '75:fixed+common'):
        left, _, right = name.split(':')[-1].partition('+')
        estimate = cdf[fit.INDIVIDUALS.index(left)].astype(float)
        if right:
            w = float(name.split(':')[0])/100 if ':' in name else .5
            estimate = w * estimate + (1-w) * cdf[fit.INDIVIDUALS.index(right)].astype(float)
        expected = (((estimate - (y[..., None] <= risk.GRID[:-1]))**2) @ risk.WIDTHS).mean(0)
        np.testing.assert_allclose(loss[methods.index(name)], expected, atol=1e-12, rtol=0.)


def test_control_counts_and_donor_alignment():
    rng = np.random.default_rng(19)
    row = dict(donors=['A', 'B', 'C'], scores=rng.random((3, 5)), methods=['a', 'b', 'c', 'd', 'e'])
    names = [*fit.INDIVIDUALS[:-1], 'risk']
    scores = rng.random((3, 11))
    contrasts = fit.assess(row, row['donors'], names, scores, draws=40)
    expected = dict(field=15, previous=5, **{k:1 for k in risk.ARMS[:-1]})
    assert {k:v['competitors'] for k,v in contrasts.items()} == expected
    with pytest.raises(ValueError):
        fit.assess(row, row['donors'][::-1], names, scores, draws=40)
