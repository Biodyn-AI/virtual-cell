import numpy as np
import pytest
from scripts import citrate1117 as m
from scripts import transfer1084 as previous


def test_response_has_natural_envelope_and_respects_label_count():
    r = m.envelope(6, (20, 39, 6, 3))
    assert 0.5 < r[0, 0] < 0.7
    assert np.all(np.triu(r, 1) == 0)
    assert np.all(r.sum(0) <= 1)
    assert np.all(np.diag(r) > 0)
    truth = np.array([.50, .09, .18, .07, .08, .04, .04])
    observed = r @ truth
    np.testing.assert_allclose(m.deconvolve(r, observed / observed.sum()), truth, atol=1e-10)


def test_ratio_one_without_background_recovers_prior():
    rng = np.random.default_rng(1117)
    samples = np.c_[rng.dirichlet(np.ones(4), 11), rng.dirichlet(np.ones(5), 11),
                    np.linspace(.001, 1., 11)]
    expected = previous.features(samples)[1] * samples[:, [-1]]
    np.testing.assert_allclose(m.mechanism(samples, 1., False)[0], expected, atol=1e-11)


def test_known_instrument_and_proxy_recovery_with_unknown_label_mass():
    a, b = np.array([.6, .05, .02, .33]), np.array([.8, .03, .11, .04, .02])
    p, q, r = m.INSTRUMENT
    latent = np.convolve(previous.precursor(a[None])[0], b)
    def measured(matrix, profile):
        signal = matrix @ profile
        return signal / signal.sum()
    truth = measured(r, latent)
    query = np.r_[measured(p, a), measured(q, b), 1 - truth[0]][None]
    actual, active = m.mechanism(query, 1., True)
    assert active.tolist() == [True]
    np.testing.assert_allclose(actual[0], truth[1:], atol=1e-11)
    query[0, -1] = .07
    expected, active = m.mechanism(query, 1., True)
    assert active.tolist() == [False]
    np.testing.assert_allclose(expected.sum(1), .07, atol=1e-11)


def test_unshifted_lactate_and_malate_do_not_require_uniform_filling():
    p, q, r = m.INSTRUMENT
    query = np.r_[p[:, 0] / p[:, 0].sum(), q[:, 0] / q[:, 0].sum(), .65][None]
    expected, active = m.mechanism(query, 1., True)
    assert active.all() and np.all(expected >= 0)
    np.testing.assert_allclose(expected.sum(1), .65, atol=1e-11)


def test_group_weighting_and_omissions_reselect_rivals():
    blocks = {"a": np.array([[.4, .44, .6], [.4, .45, .1]]), "b": np.array([[.1, .2, .3]])}
    stats = m.summary(blocks, ["new", "c1", "c2"])
    assert stats["best"] == "c1"
    assert stats["mean"]["new"] == pytest.approx(.25)
    assert stats["min_gain"] < 0
    assert stats["omissions"] == 2


def test_exact_channel_selection_and_design():
    cols = m.names("ST002586")
    assert len(cols) == 16 and all(not n.startswith("Isocitric") for n in cols)
    assert cols[9] == "Citric (459_431)"
    assert m.names("ST002859")[-1] == "Citrate459(M6)"
    assert m.names("ST001025")[-1] == "Citrate M+6"
    assert m.group("ST001025", {"Sample type": "Media", "Grouping": "IV 24h GLC"}) is None
    assert m.group("ST001025", {"Sample type": "Cells", "Grouping": "XVII 24h GLC"}) == ("XVII", "24h")
    assert m.group("ST002587", {"Treatment": "Glucose 30min"}) is None


def test_complete_case_does_not_conflate_missing_and_zero():
    raw = np.ones((5, 16))
    raw[0, 15] = np.nan
    raw[1, 15] = 0
    raw[2, 1:4] = 0
    raw[3, 10] = -.005
    raw[4, 10:16] = 0
    keep, inputs, labels, diagnostics = m.screen(raw)
    assert keep.tolist() == [False, True, False, False, False]
    assert diagnostics["missing"] == 1 and diagnostics["negative"] == 1
    assert diagnostics["no_positive"] == 2
    assert inputs.shape == (1, 10) and labels.shape == (1, 6)
    assert labels[0, 5] == 0


def test_overflow_is_never_an_input():
    raw = np.array([[1.] * 16 + [0., .2, .5]])
    raw2 = raw.copy()
    raw2[:, -1] = 10
    for a, b in zip(m.screen(raw)[:3], m.screen(raw2)[:3]):
        np.testing.assert_array_equal(a, b)
    audit = m.overflow(raw)
    assert audit["citrate"]["max_outside_share"] == pytest.approx(.5 / 7.5)
    assert audit["lactate"]["max_outside_share"] == 0


def test_projections_never_receive_test_labels():
    changed = np.array([[1.]*16])
    same = changed.copy()
    same[0, 10:] = [.5, 1.5, 0., 2., 2., 0.]
    _, x, y, _ = m.screen(changed)
    _, x2, y2, _ = m.screen(same)
    np.testing.assert_allclose(x, x2)
    assert not np.array_equal(y, y2)
