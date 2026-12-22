import numpy as np
import pytest
from scripts import systems_cd4_direction as m


def test_quadratic_reconstructed_from_participant_mses():
    rng = np.random.default_rng(918)
    a, b = rng.normal(size=(2, 9, 15))
    mse = lambda z: np.mean(z**2, axis=1)
    records = {w: mse(a+w*(b-a)) for w in m.WEIGHTS}
    g, c, error = m.curve(records)
    np.testing.assert_allclose(g, 2*np.mean(a*(b-a), axis=1))
    np.testing.assert_allclose(c, mse(b-a))
    assert error < 1.e-13
    for w in (.25, .4, .75):
        bad = {k: v.copy() for k,v in records.items()}
        bad[w][1] += 1.e-5
        with pytest.raises(ValueError):
            m.curve(bad)


def test_endpoints_regret_and_constant():
    for g,c,expected in [(-.4,1.,.2),(1.,1.,0.),(-3.,1.,1.),(0.,0.,0.)]:
        stats = m.hindsight(3., g, c)
        assert stats['weight'] == pytest.approx(expected)
        grid = np.linspace(0,1,1001)
        assert stats['mse'] == pytest.approx(min(3.+g*grid+c*grid**2))
        assert stats['regret'] == pytest.approx(3.+.4*g+.16*c-stats['mse'])


def test_percentiles_omissions_and_direction_counts():
    values = np.array([-.002, 0., .001, -.003])
    counts = np.asarray([[4,0,0,0],[0,2,2,0],[0,0,0,4]])
    row = m.summary(values,counts)
    assert row['signs'] == dict(negative=2, positive=1, zero=1)
    expected = [np.delete(values,i).mean() for i in range(len(values))]
    np.testing.assert_allclose(row['omissions'],expected,atol=1.e-15)
    np.testing.assert_allclose(row['interval'],
        np.quantile([-.002,.0005,-.003],[1/240,239/240]))


def test_swapped_mixture_labels_rejected():
    # A 25 prefix means a quarter of the FIRST named member.
    first, second = 'eight/transfer894','network915/joint'
    labels = [first,second,first+'+'+second,'25:'+first+'+'+second,
              '75:'+first+'+'+second,'shared916']
    panel = np.array([[1.,0.,.25,.25**2,.75**2,.6**2]])
    selected = m.select(labels,panel,'joint')
    assert selected[.25][0]==.75**2 and selected[.75][0]==.25**2
    m.curve(selected)
    with pytest.raises(ValueError):
        m.curve(m.select(labels,panel[:,[0,1,2,4,3,5]],'joint'))
