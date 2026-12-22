"""Synthetic tests of finite medium feedback and metabolite accounting."""
import numpy as np
import pytest

from vhcell import glycolysis_minute_reference_v1 as core
from vhcell import systems_metabolite_context as m


def test_volume_and_fermentative_flux_units():
    assert m.PHI == pytest.approx(.00091875)
    assert m.capacity(7.4) == pytest.approx(2*222/60/5250)
    assert m.density(m.PHI,.017,60) == pytest.approx(m.PHI*np.exp(.017))
    assert m.glucose_requirement(7.4,0.,60) == pytest.approx(.03885)
    assert m.glucose_requirement(7.4,.017,60) == pytest.approx(.03885*np.expm1(.017)/.017)
    with pytest.raises(ValueError):
        m.capacity(-1.)


def test_nominal_reaction_identity_and_infinite_limit():
    params = core.nominal_parameters()
    base = core.nominal_initial_state()
    derivative = list(core.rhs_minutes(base,params).values())
    y = m.start(.025,.002)
    assert len(y) == 30
    forever = m.environment(params,0.,.017,(True,True))
    closed = m.environment(params,m.PHI,.017,(False,False))
    np.testing.assert_array_equal(forever(13.,y),np.r_[derivative,0.,0.,0.])
    np.testing.assert_array_equal(closed(13.,y)[:27],derivative)
    bad = y.copy()
    bad[1] = -1.e-10
    with pytest.raises(ValueError):
        closed(15.,bad)


def test_transport_reversal_and_one_sided_clamping():
    params = core.nominal_parameters()
    for glucose,lactate,sign in [(.025,0.,1),(.0001,.05,-1)]:
        initial = m.start(glucose,lactate)
        slope = m.environment(params,m.PHI,0.,(True,True))(0.,initial)
        assert np.sign(slope[m.G]) == -sign and np.sign(slope[m.L]) == sign
        assert slope[m.G] == -slope[-3] and slope[m.L] == slope[-2]
        assert slope[-1] == 0.
        for switches in [(False,True),(True,False)]:
            restricted = m.environment(params,m.PHI,0.,switches)(0.,initial)
            expected = slope.copy()
            expected[[m.G,m.L]] *= switches
            np.testing.assert_equal(restricted,expected)


def test_exchangeable_pools_and_growth_provisioning_by_stoichiometry():
    matrix = np.asarray(core.STOICHIOMETRY)
    active = np.array([label not in ("NDPK","CK") for label in core.RATE_NAMES])
    assert np.all((m.POOLS@matrix[:,active]) == 0)
    net = m.CARBON @ matrix
    target = np.zeros(17)
    target[0] = 1.
    target[core.RATE_NAMES.index("MCT")] = -.5
    np.testing.assert_array_equal(net,target)
    initial = m.start(.0175,0.)
    growth = .017
    phi = m.density(m.PHI,growth,60)
    slope = m.environment(core.nominal_parameters(),m.PHI,growth,(True,True))(60.,initial)
    assert slope[-1] == pytest.approx(growth/60*phi*(m.CARBON@initial[:27]))
    assert slope[-3]-.5*slope[-2] == pytest.approx(phi*(m.CARBON@slope[:27]))


def test_clock_and_negative_inputs_fail_before_integration():
    initial = m.start(.0175,.002)
    for stops in ([0.,-1.],[0.,0.],[1.,2.],[0.,np.inf]):
        with pytest.raises(ValueError):
            m.solve(initial,core.nominal_parameters(),m.PHI,.017,(True,True),
                    np.asarray(stops),"tight")
    with pytest.raises(ValueError):
        m.start(-.005,0.)


def test_conservation_checks_reject_spurious_medium_and_adenylate_changes():
    initial = m.start(.0175,.002)
    x = np.stack([initial,initial])
    phi = np.full(2,m.PHI)
    report = m.balances(x,phi,(True,True))
    assert max(report.values()) == 0.
    x[1,m.G] -= .001
    with pytest.raises(ArithmeticError):
        m.balances(x,phi,(True,True))
    x[1,m.G] += .001
    x[1,core.STATE_NAMES.index("AMP")] += 1.e-6
    with pytest.raises(ArithmeticError):
        m.balances(x,phi,(True,True))


def test_observation_direction_and_metadata():
    x = m.start(.0175,.002)[:27]
    y = x.copy()
    y[core.STATE_NAMES.index("F16BP")] *= 2.
    folded = m.contrast(y,x)
    assert folded["log2"]["F16BP"] == pytest.approx(1.)
    assert folded["log2"]["Lactate"] == 0.
    assert folded["fbp_fold_limit"] > 2
    assert len(folded["log2"]) == 9


def test_reduced_affine_embedding_keeps_external_coordinates_active():
    params = core.nominal_parameters()
    init = m.start(.0175,0.)
    init[-6:-3] = [.00001,.001,.005]
    fun = m.environment(params,m.PHI,.017,(True,True))
    rhs,expand,active = m.reduce(fun,init)
    assert set((m.G,m.L)).issubset(active) and len(active)==27
    np.testing.assert_array_equal(expand(init[active]),init)
    assert np.all(np.asarray(core.STOICHIOMETRY)[24:27] == 0.)
    np.testing.assert_equal(rhs(42.,init[active]),fun(42.,init)[active])
