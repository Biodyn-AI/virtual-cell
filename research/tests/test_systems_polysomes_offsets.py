"""Study 763. Disjoint reference panels and held-chromosome comparisons."""
import numpy as np
import pytest

from scripts import systems_polysomes_offsets as fit
from vhcell.systems_field import build_field


def test_nested_memberships():
    groups = np.arange(900)%4
    for outer in range(4):
        rows = [fit.select(groups, outer, size) for size in fit.BUDGETS]
        for ids, size in zip(rows, fit.BUDGETS, strict=True):
            assert not (groups[ids] == outer).any()
            assert len(ids) == len(set(ids)) == (size or 675)
        assert set(rows[1]) < set(rows[0]) < set(rows[2]) < set(rows[3])
    with pytest.raises(ValueError):
        fit.select(groups[:64], 0, 128)


def test_disjoint_targets_and_translation():
    rng = np.random.default_rng(763)
    x = rng.normal(size=(99, 3, 2, 2))
    ref, test = np.arange(32), np.arange(80, 99)
    center = np.median(x[ref], axis=0)
    z = x[ref]-center
    expected = ((z[:,:,1,1]-z[:,:,0,1])-(z[:,:,1,0]-z[:,:,0,0])).mean(1)
    actual = fit.contrast(x[ref], center)
    np.testing.assert_allclose(actual, expected)
    q = x.copy()
    q[32:] = np.nan
    np.testing.assert_array_equal(fit.reference(q, ref)[0], actual)
    fields = {'mapped.integrated':rng.normal(size=99), '688.zero':np.zeros(99)}
    a = fit.offsets(ref, actual, fields, test)
    b = fit.offsets(ref, actual + 3., fields, test)
    for k in a:
        np.testing.assert_allclose(a[k]+3., b[k])
    np.testing.assert_allclose(a['offset.688.zero'], np.median(actual))
    with pytest.raises(ValueError):
        fit.offsets(ref, actual, fields, ref[:4])


def test_exclusion_and_reselection_on_toy():
    labels = [fit.MODEL, fit.ADAPTIVE, 'third', 'fourth', 'last']
    names, spec = build_field(labels)
    chrom = np.arange(60) % 4
    rng = np.random.default_rng(7631)
    target = rng.normal(size=len(chrom))
    pred = rng.normal(size=(5, len(chrom)))
    direct = np.array([np.abs(w*pred[i]+(1.-w)*pred[j]-target) for i,j,w in spec])
    sums, counts = fit.totals(pred, target, chrom, spec)
    np.testing.assert_allclose(sums, np.stack([direct[:, chrom==g].sum(1) for g in range(4)]))
    rows = fit.evaluate(sums, counts, labels, names, spec, 128)
    ws = fit.transfer.resample(4,128)
    observed = ws@sums/(ws@counts)[:,None]
    for m in (fit.MODEL,fit.ADAPTIVE):
        ref = labels.index(m)
        allowed = [i for i, t in enumerate(spec) if ref not in t[:2]]
        row = rows[m]['field']
        assert row['rivals'] == len(allowed)
        assert row['omission_winners'] == [names[allowed[j]] for j in observed[1:5,allowed].argmin(1)]
        delta = observed[:,allowed].min(1) - observed[:,ref]
        np.testing.assert_allclose(row['omissions'], delta[1:5], atol=1e-14)
        assert row['lower_97_5'] == pytest.approx(np.quantile(delta[5:],.0125))


def test_matched_residuals_are_independent_of_coordinate_origin():
    rng = np.random.default_rng(7632)
    y = rng.normal(size=60)
    fields = {'mapped.integrated':rng.normal(size=60)}
    train, test = np.arange(30), np.arange(30,60)
    base = fit.offsets(train, y[train], fields, test)
    shifted = fit.offsets(train, y[train]+5., fields, test)
    np.testing.assert_allclose(y[test]-base[fit.MODEL], y[test]+5.-shifted[fit.MODEL])


def test_frozen_sparse_estimates_with_synthetic_donor_fields():
    from vhcell.systems_polysomes_anchors import forecast, LABELS
    n = 900
    rng = np.random.default_rng(7633)
    raw = {'688.'+str(k):rng.normal(size=n) for k in range(115)}
    raw.update(integrated=rng.normal(size=n))
    raw.update({'estimator'+str(k):rng.normal(size=n) for k in range(30)})
    source = dict(site='Trento', forecasts=raw, y=rng.normal(size=n))
    bank = fit.transfer.forecasts(source, 'Brown', .4, .15)
    target = rng.normal(size=(n, 3, 2, 2))
    groups = np.arange(n) % 4
    test = np.flatnonzero(groups == 3)
    anchors = fit.select(groups, 3, 128)
    expected = []
    for x in (target, target.copy()):
        if expected:
            x[~np.isin(np.arange(n), anchors)] = np.nan
        y, center = fit.reference(x, anchors)
        observed = forecast(anchors, y, bank, test)
        assert tuple(observed) == LABELS
        all_estimates = {**{k:v[test] for k,v in bank.items()},
                         **fit.offsets(anchors, y, bank, test), **observed}
        assert len(all_estimates) == 616
        expected.append(np.stack(list(all_estimates.values())))
    np.testing.assert_allclose(*expected, atol=1e-12, rtol=0.)
    translated = forecast(anchors, y+5., bank, test)
    for k in observed:
        np.testing.assert_allclose(observed[k]+5., translated[k], atol=1e-10, rtol=0.)
    alt = target.copy()
    alt[test, :, 0] *= 77.
    for values in (target, alt):
        scale = fit.transfer.scale(values[:, :, 0], groups)
        if values is target:
            primary = scale[test]
        else:
            np.testing.assert_array_equal(primary, scale[test])


def test_reciprocal_site_and_reference_budget():
    fit.verify_setting('Brown_128', {'to':'Trento', 'budget':128})
    fit.verify_setting('Trento_all', {'to':'Brown', 'budget':None})
    for wrong in ({'to':'Brown','budget':128}, {'to':'Trento','budget':32}):
        with pytest.raises(ValueError):
            fit.verify_setting('Brown_128', wrong)
