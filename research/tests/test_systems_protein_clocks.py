"""Synthetic tests for the registered turnover reference."""
import numpy as np
import pytest

from scripts import systems_protein_clocks as pc


def fixture():
    # A has two distinct vectors and an exact duplicate. Ignore a legacy spelling.
    ids = np.array(list("abcdef"))
    local = dict(ids=ids, anchor=np.array([True] * 3 + [False] * 3),
                 gene=np.array(["A", "A", " A", "B", "a", ""]),
                 late_cal=np.array([[.2, .4], [.2, .4], [.8, np.nan]] + [[np.nan]*2]*3))
    truth = dict(ids=ids, late=np.array([[np.nan]*2]*3 + [[.75, .25], [.4, .4], [.7, .8]]))
    return np.array(["A", "B", "C"]), local, truth


def test_reconstruct_genes():
    f, n, info = pc.fractions(*fixture())
    np.testing.assert_allclose(f, [.45, .5, np.nan])
    assert n.tolist() == [2, 2, 0]
    assert info["duplicate_vectors"] == 1
    assert info["unmatched_rows"] == 2


@pytest.mark.parametrize("kind", ["ids", "bad", "roles", "gene", "duplicate", "physical", "inf"])
def test_guard(kind):
    axis, local, truth = fixture()
    if kind == "ids":
        truth["ids"] = truth["ids"][::-1]
    if kind == "bad":
        truth["late"][3, 0] = 1.01
    if kind == "roles":
        truth["late"][0, 0] = .7
    if kind == "gene":
        local["gene"][3] = "A"
    if kind == "duplicate":
        local["ids"][1] = "a"
    if kind == "physical":
        local["physical"], truth["physical"] = ["a","b"], ["b","a"]
    if kind == "inf":
        truth["late"][3, 0] = np.inf
    with pytest.raises(ValueError):
        pc.fractions(axis, local, truth)


def test_conversion():
    np.testing.assert_allclose(pc.time_min(np.array([.5, .25, 1, 0, np.nan])),
                               [1440, 720, np.nan, np.nan, np.nan])


def test_robust_calibration():
    raw = 2. ** np.linspace(8, 12, 100)
    native = 2. ** (4 + .6*np.log2(raw))
    native[15] = 1e5
    mapped, shifted, fit = pc.project(raw, native)
    assert fit["slope"] == pytest.approx(.6)
    assert fit["intercept"] == pytest.approx(4.)
    assert mapped[15] == pytest.approx(2. ** (4 + .6*np.log2(raw[15])))
    assert shifted[65] / shifted[35] == pytest.approx(raw[65] / raw[35])
    assert mapped[0] == pytest.approx(2. ** np.quantile(np.log2(native), .01))
    assert np.isnan(pc.project(raw[:19], native[:19])[0]).all()
    assert np.isnan(pc.project(raw, native[::-1])[0]).all()
    assert np.isnan(pc.project(np.ones_like(raw), native)[0]).all()


def test_independent_sources_and_native_first():
    f = np.array([[.4, .4, .7, .5], [np.nan, np.nan, np.nan, .8], [.4, .5, np.nan, .4]])
    values = np.array([[100, 500, 400, 900], [np.nan]*3+[300], [400, 2500, np.nan, 200]])
    bank = pc.combine(f, values, np.array([np.nan, np.nan, 611.25]), np.array([0, 0, 1]))
    np.testing.assert_allclose(bank["external_min"], [200, np.nan, 1000])
    np.testing.assert_allclose(bank["protein_half_min"], [200, np.nan, 611.25])
    np.testing.assert_allclose(bank["with_dundee_min"], [200, 300, 611.25])
    assert bank["source_count"].tolist() == [2, 0, 2]
    assert bank["protein_half_min"][2] == 611.25


def test_stratified_shuffle():
    old = np.tile([.5, .4, .3, .2], (32,1))
    old[16:,0] = np.nan
    native = np.full(32, np.nan)
    native[0] = 200
    site = 50 * np.arange(1,33)[:,None] * old
    mask = np.arange(32) % 2
    bank = pc.combine(old, site, native, mask)
    assert not np.array_equal(bank["protein_half_min"], bank["protein_shuffle_min"])
    assert bank["protein_shuffle_min"][0] == 200
    for modeled in [0,1]:
        for count in [2,3]:
            rows = (mask == modeled) & (bank["source_count"] == count)
            np.testing.assert_array_equal(np.sort(bank["protein_shuffle_min"][rows]),
                                          np.sort(bank["protein_half_min"][rows]))


def test_no_held_labels():
    r = np.linspace(.2, .8, 120)
    f = np.column_stack((r, .9*r, .95*r, r[::-1]))
    native = 200 + np.arange(120)*4.
    chrom = np.arange(120) % 5
    first = pc.crossfit(f, native, chrom)
    native[chrom == 1] = 1e9
    second = pc.crossfit(f, native, chrom)
    for k in first:
        np.testing.assert_equal(first[k][chrom == 1], second[k][chrom == 1])
    assert np.isfinite(first["combined"][chrom == 1]).all()


def test_paired_omissions():
    native = np.full(6, 1440.)
    chrom = np.array([1, 2, 2, 3, 3, 3])
    pred = np.array([720., 1440., 1440., 2880., 2880., 2880.])
    summary = pc.performance(native, pred, np.full(6, 720.), chrom)
    assert summary["mae"] == pytest.approx(4/6)
    assert summary["gain_vs_median"] == pytest.approx(2/6)
    assert summary["omission_min"] == pytest.approx(0.)
    assert summary["omission_max"] == pytest.approx(2/3)


def test_verification():
    genes, local, truth = fixture()
    observed, count, _ = pc.fractions(genes, local, truth)
    pc.recheck(genes, local, truth, observed, count)
    observed[1] += .003
    with pytest.raises(AssertionError):
        pc.recheck(genes, local, truth, observed, count)
    f = np.linspace(.15, .55, 111)
    native = np.exp2(8 + f)
    raw = pc.time_min(f)
    projected, _, _ = pc.project(raw, native)
    assert pc.audit_map(raw, native, projected) < 1.e-10
    projected[3] += .01
    with pytest.raises(AssertionError):
        pc.audit_map(raw, native, projected)
