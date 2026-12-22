"""Check historical packet integrity, held-site fitting and all new probability comparisons."""
import json

import numpy as np
import pytest

from scripts import repeat_panel_probability_score as study
from scripts.repeat_surface_score import GRID, WIDTHS


def test_each_of_the_248_distributions():
    rng = np.random.default_rng(128)
    cdf = np.sort(rng.random((14, 9, 6, 64), dtype=np.float32), axis=-1)
    y = rng.poisson(12, (9, 6))
    names, losses = study.measure(cdf, y)
    assert len(set(names)) == len(names) == 248 and names[-1] == 'probability'
    assert losses.shape == (248, 6)
    for i, name in enumerate(names):
        tag, _, pair = name.rpartition(':')
        first, _, other = pair.partition('+')
        estimate = cdf[study.INDIVIDUALS.index(first)].astype(float)
        if other:
            assert 'probability' not in (first, other)
            w = int(tag)/100 if tag else .5
            estimate = w * estimate + (1-w) * cdf[study.INDIVIDUALS.index(other)].astype(float)
        direct = ((estimate - (y[..., None] <= GRID[:-1]))**2 @ WIDTHS).mean(0)
        np.testing.assert_allclose(losses[i], direct, atol=1e-12, rtol=0.)


def test_control_and_reselected_fields_keep_duplicates():
    rng = np.random.default_rng(84)
    donors = ['S1', 'S2', 'S3']
    names = study.measure(np.ones((14, 2, 6, 64)), np.ones((2, 6)))[0]
    row = dict(donors=donors, scores=rng.random((3, 248)))
    old = dict(donors=donors, scores=np.full((3, 2), 1e-6))
    prior = [(tag, ['channel', 'kumo'], old) for tag in ('prior', 'risk', 'channel', 'validation')]
    checks = study.assess(prior, names, row, draws=40)
    assert set(checks) == {'field', 'previous', *study.INDIVIDUALS[:-1]}
    assert checks['previous']['competitors'] == 8
    assert checks['field']['competitors'] == 255 and checks['field']['winner'] == 'prior:channel'
    assert all(checks[k]['winner'] == k for k in study.INDIVIDUALS[:-1])
    row['donors'] = donors[::-1]
    with pytest.raises(ValueError):
        study.assess(prior, names, row, draws=40)


def test_recover_named_inputs_and_detect_changes(tmp_path):
    key = 'S-1'
    for folder in ('calibration', 'outcomes', 'paired', 'local', 'forecasts'):
        (tmp_path / folder).mkdir()
    ids = np.arange(128, 896)
    ref = dict(x=np.ones((128, 7), int), y=np.ones((128, 6), int), reference_ids=np.arange(128))
    paired = tmp_path / 'paired/S-1.npz'
    np.savez(paired, **ref)
    np.savez(tmp_path / 'calibration/S-1.npz', **ref, ids=ids, query=np.ones((768, 7), int))
    np.savez(tmp_path / 'outcomes/S-1.npz', y=np.full((768, 6), 13), ids=ids)
    local = np.full((128, 6, 64), .125, np.float32)
    np.savez(tmp_path / 'local/S-1.npz', cdf=local, ids=ref['reference_ids'], source=study.digest(paired))
    names = list(reversed(study.SOURCES)) + ['conditional', 'person', 'marker']
    path = tmp_path / 'forecasts/S-1.npz'
    levels = np.arange(13, dtype=np.float32) / 16
    cdf = np.broadcast_to(levels[:, None, None, None], (13, 768, 6, 64))
    np.savez_compressed(path, cdf=cdf, ids=ids, shifted=local * 2)
    manifest = {str(f.relative_to(tmp_path)): study.digest(f) for f in tmp_path.glob('*/*.npz')}
    previous = dict(individuals=names, forecasts={key: study.digest(path)})
    args = (tmp_path, manifest, manifest, tmp_path, manifest, previous, key)
    sample, field, folds, y = study.packet(*args)
    assert tuple(field) == study.SOURCES and 'hidden' not in sample and np.all(y == 13)
    for k in field:
        assert np.all(field[k] == levels[names.index(k)])
    np.testing.assert_array_equal(folds, np.stack((local * 2, local)))
    previous['forecasts'][key] = 'wrong'
    with pytest.raises(ValueError):
        study.packet(*args)
    previous['forecasts'][key] = study.digest(path)
    outcome = tmp_path / 'outcomes/S-1.npz'
    np.savez(outcome, y=y, ids=ids[::-1])
    with pytest.raises(ValueError):
        study.packet(*args)
    manifest['outcomes/S-1.npz'] = study.digest(outcome)
    with pytest.raises(ValueError):
        study.packet(*args)


def test_forecasts_use_omitted_study_coefficients(tmp_path, monkeypatch):
    # All sites receive the same inputs, but different outcomes. A deployment fit
    # incorrectly reused for evaluation would produce identical predictions.
    prior, archive, roster, packets, records = {}, {}, {}, {}, {}
    sample = dict(x=np.ones((128, 7), int), y=np.ones((128, 6), int),
                  query=np.ones((2, 7), int), ids=np.arange(2))
    field = {k: np.full((2, 6, 64), .5, np.float32) for k in study.SOURCES}
    ref = np.full((2, 128, 6, 64), .5, np.float32)
    base, terms = study.model.design(sample['x'], sample['y'], sample['query'], field, ref)
    for i, (site, count) in enumerate(study.SIZES.items()):
        keys = [f'{site}-{j}' for j in range(count)]
        y = np.full((2, 6), i * 10)
        names, gram = study.model.moments(base, terms, y)
        records[site] = np.stack([gram] * count)
        marker = study.measure(np.stack([base] * 14), y)[1]
        prior[site] = dict(donors=keys, methods=['old'])
        archive[site] = dict(donors=keys, marker_losses=[marker] * count)
        for k in keys:
            roster[k + '.npz'] = k
            packets[k] = (sample, field, ref, y)
    path = tmp_path / 'roster.json'
    path.write_text(json.dumps(roster))
    manifest = {'paired/' + name: key for name, key in roster.items()}
    manifest['historical/results/repeat_panel_validation.json.gz'] = 'validation'
    old = dict(methods=[*study.SOURCES, *range(201)], channel='channel', panel_risk='risk',
               forecasts=packets, sites=archive)
    reports = dict(panel_validation=(old, 'validation'), channel_transfer=(old, 'channel'),
                   panel_risk=(dict(old, methods=list(range(146))), 'risk'))
    monkeypatch.setattr(study, 'previous', lambda: prior)
    monkeypatch.setattr(study, 'report_file', lambda label, kind: reports[label])
    monkeypatch.setattr(study, 'manifest', lambda *args: manifest)
    monkeypatch.setattr(study, 'signed', lambda *args: path)
    monkeypatch.setattr(study, 'packet', lambda *args: packets[args[-1]])
    monkeypatch.setattr(study, 'assess', lambda *args: {})
    report = study.run(tmp_path, tmp_path, tmp_path, tmp_path)
    assert report['deploy'] == study.model.fit(names, records)
    for site, row in report['sites'].items():
        expected = study.model.fit(names, records, omit=site)
        assert row['fit'] == expected and row['fit'] != report['deploy']
        with np.load(tmp_path / 'forecasts' / (row['donors'][0] + '.npz')) as src:
            assert set(src.files) == {'ids', 'cdf'}
            for j, arm in enumerate(study.ARMS, start=10):
                np.testing.assert_array_equal(src['cdf'][j], study.model.apply(base, terms, expected[arm]))
