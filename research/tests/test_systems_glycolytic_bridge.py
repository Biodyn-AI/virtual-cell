"""Numerical and alignment tests with synthetic protein signals only."""
import numpy as np
import pytest

from vhcell import systems_glycolytic_bridge as b
from vhcell import glycolysis_minute_reference_v1 as core
from vhcell import systems_metabolite_context as bath
from scripts import systems_glycolytic_bridge as issue


def manufactured():
    genes = np.array(["PFKP", "PKM", "GAPDH", "HK1", "GPI"])
    values = np.arange(16)[:, None] * np.array([3, 5, 4, 1, 2])[None, :] * .001
    return genes, np.asarray(b.CLOCKS), values


def test_exact_matching_mask_and_no_late_influence():
    genes, minutes, values = manufactured()
    signal = b.inputs(genes, minutes, values, genes)
    assert b.SYMBOLS == ("HK1", "GPI", "PFKP", "GAPDH")
    np.testing.assert_array_equal(signal, values[:9, [3, 4, 0, 2]])
    values[1:, 1] = -.45
    values[9:, :] = 9999.
    np.testing.assert_array_equal(signal, b.inputs(genes, minutes, values, genes))


def test_source_alignment_guards():
    g, m, x = manufactured()
    for bad in (g[::-1], np.roll(g, 1), g[:-1]):
        with pytest.raises(ValueError):
            b.inputs(g, m, x, bad)
    for symbol in ("PKM", "hk1"):
        bad = g.copy()
        bad[3] = symbol
        with pytest.raises(ValueError):
            b.inputs(bad, m, x, bad)
    for other in (x[:-1], np.full_like(x, np.nan), x + .001):
        with pytest.raises(ValueError):
            b.inputs(g, m, other, g)
    with pytest.raises(ValueError):
        b.inputs(g, m + 1, x, g)


def test_control_assignment_and_time_limits():
    g, m, x = manufactured()
    signal = b.inputs(g, m, x, g)
    arms = b.arms(signal)
    assert list(arms) == ["coupled", "flat", "permuted", "positive", "negative"]
    np.testing.assert_equal(arms["permuted"], signal[:, [3, 0, 1, 2]])
    np.testing.assert_equal(arms["flat"], 0.)
    np.testing.assert_equal(arms["negative"], -arms["positive"])
    np.testing.assert_equal(arms["positive"][1:], .125)
    np.testing.assert_equal(arms["negative"][0], 0.)
    np.testing.assert_allclose(b.interpolate(signal, 75), (signal[-2]+signal[-1]) / 2)
    for t in (-1, 90.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            b.interpolate(signal, t)


@pytest.mark.parametrize("scale", [0., .125, -.125, 1.0])
def test_direct_rate_multiplication_and_transport(scale):
    init = bath.start(.01, .003)
    init[1:12] = np.linspace(.001, .002, 11)
    row = np.array([scale, 0., -scale, scale / 3])
    base = core.nominal_parameters()
    params = b.parameters(row)
    for name in base:
        if name not in {k + "_Conc" for k in b.SYMBOLS}:
            assert params[name] == base[name]
    values = dict(zip(bath.STATES, init[:27].tolist()))
    rates = core.rates(values, base)
    for name, effect in zip(b.SYMBOLS, row):
        rates[name] *= 2.**effect
    np.testing.assert_allclose(list(core.rates(values, params).values()), list(rates.values()), rtol=2e-15)
    for finite in (True, False):
        dx = b.derivative(init, row, finite)
        assert dx[-1] == 0.
        assert dx[bath.G] == -dx[-3] * finite
        assert dx[bath.L] == dx[-2] * finite
        assert dx[-3] == pytest.approx(bath.PHI * rates["GLUT"])
        assert dx[-2] == pytest.approx(bath.PHI * rates["MCT"])
        np.testing.assert_allclose(bath.POOLS @ dx[:27], 0., atol=1e-12)
        assert bath.PHI * (bath.CARBON @ dx[:27]) == pytest.approx(dx[-3] - .5*dx[-2])
        if scale == 0:
            previous = bath.environment(base, bath.PHI, 0., (finite, finite))
            np.testing.assert_array_equal(dx, previous(0., init))


def test_invalid_trial_and_unsound_drives_stop():
    init = bath.start(.01, .003)
    for change in ([np.nan]*4, [1.e6]*4, [1.]*3, [-1.e6]*4):
        with pytest.raises(ValueError):
            b.parameters(change)
    init[3] = -1.e-16
    with pytest.raises(ValueError):
        b.derivative(init, np.zeros(4), True)


def test_independent_replay_catches_inconsistent_rates_and_medium():
    x = bath.start(.013, .001)
    y = np.tile(x, (91, 1))
    drive = np.zeros((9, 4))
    rates = np.tile(list(core.rates(dict(zip(bath.STATES, x[:27].tolist())),
                                     core.nominal_parameters()).values()), (91, 1))
    checked = issue.audit(y, rates, drive, True)
    assert max(checked.values()) == 0.
    altered = rates.copy()
    altered[7, 0] += .002
    with pytest.raises(ArithmeticError):
        issue.audit(y, altered, drive, True)
    y[8, bath.G] += 2e-10
    with pytest.raises(ArithmeticError):
        issue.audit(y, rates, drive, True)


def test_grade_comparison_and_relative_direction():
    x = np.tile(bath.start(.013, .001), (91, 1))
    y = x.copy()
    y[3:, bath.STATES.index("G6P")] *= .5
    response = issue.ratios(y, x)
    assert response.shape == (91, 9)
    np.testing.assert_allclose(response[3:, bath.STOCKS.index("G6P")], -1.)
    np.testing.assert_array_equal(response[:3], 0.)
    assert issue.discrepancy(x, x, 1e-10, 1e-5) == 0.
    with pytest.raises(ArithmeticError):
        issue.discrepancy(x, y, 1e-10, 1e-5)
    y[3, bath.STATES.index("ATP")] = 0.
    with pytest.raises(ValueError):
        issue.ratios(y, x)


def test_authenticated_primary_refuses_wrong_or_missing_lock(tmp_path):
    with pytest.raises(ValueError):
        issue.checked(tmp_path/"absent", None)
    f = tmp_path/"primary.json"
    f.write_bytes(b"abc")
    with pytest.raises(ValueError):
        issue.checked(f, "b"*64)
    assert issue.checked(f, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == f


def test_saved_summary_reports_both_sign_and_numerical_resolution():
    base = np.tile(bath.start(.01, .003), (91, 1))
    plus = base.copy()
    plus[5, 2] *= 2.
    plus[-1, 2] /= 2.
    np.testing.assert_equal(bath.STATES[2], "G6P")
    fine = issue.ratios(plus, base)
    cross = issue.describe(fine, fine)
    assert cross["G6P"]["t_peak"] == 5
    assert cross["G6P"]["peak"] == 1.
    assert cross["G6P"]["terminal"] == -1.
    assert cross["G6P"]["resolved"]
    assert not cross["ATP"]["resolved"]
    assert not issue.describe(fine, np.zeros_like(fine))["G6P"]["resolved"]


def test_branch_clocks_and_carryover(monkeypatch):
    from types import SimpleNamespace
    calls = []

    def step(fun, interval, start, *, t_eval, **kw):
        assert kw["method"] == "BDF"
        assert kw["atol"] == b.TOLERANCES["fine"][1]
        assert kw["first_step"] == 1.e-8
        lo, hi = interval
        np.testing.assert_array_equal(t_eval, np.arange(lo+1, hi+1))
        assert start[0] == pytest.approx(.012 + lo*1e-8)
        np.testing.assert_equal(start[-3:], 0.)
        assert np.isfinite(kw["jac"](lo, start)).all()
        calls.append(interval)
        y = np.tile(start[:, None], (1, len(t_eval)))
        y[0] += (t_eval-lo)*1e-8
        return SimpleNamespace(success=True, t=t_eval, y=y)

    monkeypatch.setattr(b, "solve_ivp", step)
    prepared = bath.start(.012, .001)[:27]
    drive = b.arms(np.zeros((9, 4)))["positive"]
    x, rates = b.integrate("fine", prepared=prepared, drive=drive, finite=True)
    assert calls == list(zip(b.KNOTS[:-1], b.KNOTS[1:]))
    assert x.shape == (91, 30)
    assert rates.shape == (91, 17)
    assert rates[5, 1] / rates[0, 1] == pytest.approx(2.**.125)
    with pytest.raises(ValueError):
        b.integrate("fine", drive=drive, finite=True)
    with pytest.raises(ValueError):
        b.integrate("fine", drive=drive[:-1], prepared=prepared)


def test_separate_arm_controls_and_complete_artifacts(monkeypatch, tmp_path):
    import json
    from hashlib import sha256
    (tmp_path/"plan.md").write_bytes(b"synthetic")
    (tmp_path/"frozen.sha256").write_text("synthetic")
    monkeypatch.setattr(issue, "PLAN", sha256(b"synthetic").hexdigest())
    monkeypatch.setattr(issue, "normal_pressure", lambda: None)
    monkeypatch.setattr(issue, "read", lambda folder, pin: (np.zeros((9, 4)), "synthetic"))

    def flat(grade, *, drive=None, prepared=None, finite=False):
        y = bath.start(.013, .001)
        n = 101 if prepared is None else 91
        path = np.zeros((n, 4)) if drive is None else np.stack([b.interpolate(drive, i) for i in range(n)])
        rates = [list(core.rates(dict(zip(bath.STATES, y[:27].tolist())), b.parameters(z)).values())
                 for z in path]
        return np.tile(y, (n, 1)), np.array(rates)

    monkeypatch.setattr(issue.b, "integrate", flat)
    issue.issue(tmp_path, "synthetic")
    summary = json.loads((tmp_path/"issued"/"issued.json").read_text())
    assert len(summary["checks"]) == len(summary["files"]) == 22
    assert len(summary["contrasts"]) == 12
    for name, digest in summary["files"].items():
        issue.checked(tmp_path/"issued"/name, digest)
    assert max(row["scaled_states"] for row in summary["checks"].values() if "scaled_states" in row) == 0.
