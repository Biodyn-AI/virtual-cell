"""Synthetic study 686 controls. No RNA, protein or real assay inputs."""
from copy import deepcopy

import numpy as np
import pytest

from scripts import systems_polymerase_controls as pc


def fixture(assay, n=192):
    pol = assay == "polymerase"
    times = np.array([0, 0, 20, 20, 60, 60] if pol else [0, 0, 20, 40, 60, 120, 240])
    ids = [2467770, 2467771, *range(2467776, 2467780)] if pol else [2474888, 2474889, *range(2474895, 2474900)]
    windows = ["promoter", "early_body", "full_body", "distal"] if pol else ["acetyl"]
    rng = np.random.default_rng(42 + int(pol))
    genes = np.array([f"TEST{i}" for i in range(n)])
    depth = 15.e6 * rng.uniform(.7, 1.4, len(times))
    alt = 15.e6 / depth * rng.uniform(.8, 1.2, len(times))
    reads = rng.poisson(25., (len(windows), n, len(times))).astype(float)
    lengths = np.full(reads.shape[:2], 5000)
    lengths[:, 0] = 0
    reads[:, 0] = np.nan
    reads[:, 1] = 0
    if pol:
        reads[2, 2] = np.nan
        lengths[2, 2] = 0
    def ratios(scale):
        means = [(scale[times == t] * reads[..., times == t]).mean(-1) for t in np.unique(times)]
        return np.log2((1 + np.stack(means[1:], -1)) / (1 + means[0][..., None]))
    return dict(names=np.array(windows), minutes=times, samples=np.array([f"GSM{i}" for i in ids]),
                genes=genes, depth=depth, counts=reads, length=lengths, alternative=alt,
                log2fc=ratios(15.e6 / depth), sensitivity=ratios(alt))


@pytest.mark.parametrize("assay", ["polymerase", "histone"])
def test_verify_rejects_bad_rosters_windows_and_counts(assay):
    bank = fixture(assay)
    assert pc.verify(bank, bank["genes"], assay) < 1.e-12
    for key in ["genes", "samples", "minutes"]:
        changed = dict(bank, **{key: bank[key][::-1]})
        with pytest.raises((ValueError, AssertionError)):
            pc.verify(changed, bank["genes"], assay)
    for key in ["counts", "sensitivity", "log2fc", "length"]:
        changed = deepcopy(bank)
        changed[key][0, 0] = 1.
        with pytest.raises((ValueError, AssertionError)):
            pc.verify(changed, bank["genes"], assay)
    changed = deepcopy(bank)
    changed["counts"][0, 2, 3] += 5
    with pytest.raises((ValueError, AssertionError)):
        pc.verify(changed, bank["genes"], assay)


def test_piecewise_and_lag_and_fade():
    at = np.array([[2., -2.], [0., 1.]])
    times = np.asarray(pc.CLOCKS)
    interp = pc.trace(at, [20, 60])
    np.testing.assert_array_equal(interp[times == 30], [[1., .25]])
    np.testing.assert_array_equal(interp[times == 2880], [[-2., 1.]])
    step = pc.trace(at, [20, 60], step=True)
    assert (step[times < 20] == 0).all()
    assert (step[(times >= 20) & (times < 60)] == [2., 0.]).all()
    assert (step[times >= 60] == [-2., 1.]).all()
    np.testing.assert_array_equal(pc.trace(at, [20, 60], lag=20)[times == 40], [[2., 0.]])
    np.testing.assert_array_equal(pc.trace(at, [20, 60], fade=True)[times == 180], [[-1., .5]])


def test_replicate_weight_and_fold_isolation():
    groups = np.arange(400) % 4
    reporters = np.repeat(np.array([-2., 0., 1., 3., 0.]), 80)
    ratios = np.stack((reporters, 2 * reporters), axis=-1)
    ratios = np.stack([ratios, ratios * [1, -1]], axis=1)
    counts = np.full((400, 3, 2), 24.)
    expected = reporters * 1.5 * (2 * .8 / 1.8)
    fitted, gap = pc.reliable(ratios, counts, groups)
    assert gap < 1.e-12
    np.testing.assert_allclose(fitted[:, 0], expected)
    np.testing.assert_array_equal(fitted[:, 1], 0.)
    ratios[0] = 1.e5
    modified = pc.reliable(ratios, counts, groups)[0]
    np.testing.assert_array_equal(fitted[4::4], modified[4::4])


def test_count_bands_and_sparse_fallback():
    groups = np.arange(400) % 4
    levels = np.repeat([2., 5., 15., 50., 150.], 80)
    counts = np.broadcast_to(levels[:, None, None], (400, 3, 2)).copy()
    tr = np.tile(np.repeat([-1., 1.], 4), 50)
    sign = np.where(np.isin(levels, [2., 15., 150.]), 1., -1.)
    ratios = np.stack([tr, tr * sign * 2.], axis=-1)
    ratios = np.stack([ratios, ratios], axis=1)
    # Keep both signs balanced in every training group after excluding missing rows.
    counts[[0, 4]] = np.nan
    ratios[[0, 4]] = np.nan
    estimate, gap = pc.reliable(ratios, counts, groups)
    assert gap < 1.e-12
    assert (estimate[0] == 0).all()
    np.testing.assert_array_equal(estimate[sign < 0], 0.)
    assert (np.abs(estimate[(sign > 0) & np.isfinite(ratios[:, 0, 0])]) > .1).all()
    sparse = counts.copy()
    sparse[80:160] = 2.
    sparse[80] = 5.
    estimate, _ = pc.reliable(ratios, sparse, groups)
    assert estimate[80, 0] != 0.


def test_complementary_replicate_and_features():
    bank = fixture("polymerase")
    mark = fixture("histone")
    x = pc.features(bank, mark, 0)
    assert x.shape == (192, 4 * 5 + 8)
    assert not x[0].any()
    assert x[1].any()
    np.testing.assert_array_equal(x[:, :20], pc.features(bank, None, 0))
    bank["counts"][:, 3:, 1::2] *= 3.
    np.testing.assert_array_equal(x, pc.features(bank, mark, 0))
    assert not np.array_equal(x, pc.features(bank, mark, 1))
    groups = np.arange(len(x)) % 4
    y = bank["log2fc"][2].copy()
    one, gap = pc.fit_split(x, y, groups, 0)
    assert gap < 1.e-12
    y[(groups == 0) & np.isfinite(y[:, 0])] += 100.
    two, _ = pc.fit_split(x, y, groups, 0)
    np.testing.assert_array_equal(one[::4], two[::4])
    assert not np.array_equal(one[1::4], two[1::4])
    assert (one[0] == 0.).all()


def test_no_change_and_serialized_order():
    pol = fixture("polymerase")
    mark = fixture("histone")
    for bank in pol, mark:
        bank["counts"][:, 1:] = np.where(np.isfinite(bank["counts"][:, 1:]), 0., np.nan)
        bank["log2fc"] = np.where(np.isfinite(bank["log2fc"]), 0., np.nan)
        bank["sensitivity"] = bank["log2fc"].copy()
    x, checks = pc.forecast(pol, mark, np.tile(["1", "2", "X", "Y"], 48))
    assert list(pc.NAMES) == ("zero promoter early full distal acetyl full05 full10 full25 full50 past "
                              "full_alt early_centered full_centered reliability reliability_lag trees_pol "
                              "trees_ac trees_centered trees_quarter trees_lag trees_fade").split()
    assert x.shape == (22, 16, 192) and x.dtype == np.float64 and not x.any()
    assert max(checks.values()) < 1.e-12


def test_forecast_contract_and_all_chromosome_folds():
    pol = fixture("polymerase")
    mark = fixture("histone")
    x, checks = pc.forecast(pol, mark, np.tile(["1", "2", "X", "Y"], 48))
    signals = dict(zip(pc.NAMES, x, strict=True))
    assert np.isfinite(x).all() and not x[:, 0].any() and not x[:, :, 0].any()
    np.testing.assert_array_equal(signals["full25"], .25 * signals["full"])
    np.testing.assert_array_equal(signals["trees_quarter"], .25 * signals["trees_centered"])
    np.testing.assert_array_equal(signals["trees_lag"][pc.CLOCKS.index(40)],
                                  signals["trees_centered"][pc.CLOCKS.index(20)])
    assert max(checks.values()) < 1.e-12
    np.testing.assert_array_equal(pc.folds(["4", "1", "22", "X", "Y", "MT", "unplaced"]), [0, 1, 2, 3, 0, 0, 0])
