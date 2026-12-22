import json

import numpy as np
import pytest

from scripts import repeat_external_fit as fit
from scripts.repeat_external_match import EXPERTS, profile
from scripts.repeat_surface_score import WIDTHS


def test_short_marker_losses_recover_both_prior_students_from_signed_pairs():
    # Distinct signed errors for every expert and marker give nontrivial cross terms.
    experts = EXPERTS['short']
    errors = dict(zip(experts, np.random.default_rng(42).normal(size=(14, 6))))
    prior = dict(methods=experts[:9][::-1], marker_scores=[
        np.stack([errors[k]**2 for k in experts[:9][::-1]], axis=1)])
    values = {k: errors[k]**2 for k in ('hard', 'mentor', 'soft')}
    row = {}
    for k in ('neighbor_local', 'capture_stress'):
        for label, weight in [('', .5), ('25:', .25), ('75:', .75)]:
            values[label + 'hard+' + k] = (weight * errors['hard'] + (1-weight) * errors[k])**2
        row[k.split('_')[0]] = [[0.] * 51 + [np.mean(errors[k]**2)]]
    row.update(methods=list(values), marker_losses=[list(values.values())])
    expected = np.stack([errors[k]**2 for k in experts], axis=1)
    np.testing.assert_allclose(fit.short_losses(prior, row, 0), expected, atol=1e-12)
    row['capture'][0][-1] += .01
    with pytest.raises(ValueError, match='aggregate'):
        fit.short_losses(prior, row, 0)


@pytest.mark.parametrize('budget,n', [('full', 128), ('short', 16)])
def test_export_matches_direct_error_products_and_rejects_mixed_budgets(budget, n):
    x = np.arange(n * 7).reshape(n, 7)
    query = np.ones((768, 7), int)
    y = np.zeros((768, 6), int)
    values = np.linspace(.1, .95, 14 * 6, dtype=np.float32).reshape(14, 6)
    cdf = np.broadcast_to(values[:, None, :, None], (14, 768, 6, 64))
    errors = values.astype(float) - 1
    expected = np.einsum('it,jt->tij', errors, errors) * WIDTHS.sum()
    losses = expected.diagonal(axis1=1, axis2=2)
    record = fit.record(budget, x, query, cdf, y, losses)
    assert set(record) == {'profile', 'gram'}
    json.dumps(record, allow_nan=False)
    np.testing.assert_allclose(record['gram'], expected, atol=2e-12)
    np.testing.assert_array_equal(record['profile'], profile(x, query))
    with pytest.raises(ValueError, match='budget'):
        fit.record('short' if budget == 'full' else 'full', x, query, cdf, y, losses)
    with pytest.raises(ValueError, match='marker'):
        fit.record(budget, x, query, cdf, y, losses[:, ::-1])


def test_forecast_selection_checks_both_digests_and_ids(tmp_path):
    path = tmp_path / 'forecasts' / 'donor.npz'
    path.parent.mkdir()
    ids = np.arange(768)
    cdf = np.zeros((2, 768, 6, 64), np.float32)
    cdf[1] = .5
    np.savez_compressed(path, cdf=cdf, ids=ids)
    sha = fit.digest(path)
    report = dict(individuals=['a', 'b'], forecasts={'donor': sha})
    manifest = {'forecasts/donor.npz': sha}
    args = (tmp_path, manifest, report, 'donor')
    np.testing.assert_array_equal(fit.forecasts(*args, ids, ['b', 'a']), cdf[::-1])
    with pytest.raises(ValueError):
        fit.forecasts(*args, ids[::-1], ['a'])
    report['forecasts']['donor'] = '0'*64
    with pytest.raises(ValueError):
        fit.forecasts(*args, ids, ['b'])
    manifest['forecasts/donor.npz'] = '0'*64
    with pytest.raises(ValueError):
        fit.forecasts(*args, ids, ['b'])


@pytest.mark.parametrize('budget,source,parents', [
    ('short', 'mentor_transfer', [('short', 215), ('reduced', 218)]),
    ('full', 'panel_kernel', [('sparse', 213), ('pooled', 214)]),
])
def test_export_reads_only_requested_history(monkeypatch, tmp_path, budget, source, parents):
    sites = {k: {'donors': [f'{k}-{i:02}' for i in range(n)]} for k, n in fit.SITES.items()}
    roster = {key: 'sha' for row in sites.values() for key in row['donors']}
    individuals = fit.mentor.INDIVIDUALS if budget == 'short' else EXPERTS['full']
    report = dict(sites=sites, forecasts=roster, individuals=individuals)
    calls = []

    def study(root, requested, prefix, protocol, *args):
        assert requested == budget and root.parent == tmp_path
        calls.append((prefix, protocol))
        pair = ('Stanford', 'Berlin') if protocol in (213, 215) else ('Miami', 'Melbourne')
        return {k: [{} for _ in sites[k]['donors']] for k in pair}

    monkeypatch.setattr(fit, 'report_file', lambda label, _: (report, label))
    stage = {f'historical/results/repeat_{source}.json.gz': source}
    monkeypatch.setattr(fit, 'manifest', lambda *args: stage)
    monkeypatch.setattr(fit, 'digest', lambda path: 'sha')
    monkeypatch.setattr(fit, 'study', study)
    spec = fit.run(tmp_path, budget)
    assert calls == parents
    assert set(spec) == {'budget', 'experts', 'hashes', 'sites'}
    assert spec['experts'] == EXPERTS[budget] and spec['budget'] == budget
    assert {k: len(v) for k, v in spec['sites'].items()} == fit.SITES
