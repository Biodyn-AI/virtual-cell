"""Synthetic family 213 calculations. No acquisition files are needed."""

import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import repeat_sparse_score as score
from scripts.repeat_surface_score import GRID, WIDTHS, permuted_scores

NAMES = (
    'marginal neighbors_log_5 neighbors_log_15 neighbors_log_40 neighbors_rank_5 neighbors_rank_15 '
    'neighbors_rank_40 neighbors_clr_5 neighbors_clr_15 neighbors_clr_40 ridge_cdf_1 ridge_normal_1 '
    'ridge_cdf_25 ridge_normal_25 ridge_cdf_100 ridge_normal_100 kernel_0.5_0.1 kernel_0.5_1.0 '
    'kernel_1.0_0.1 kernel_1.0_1.0 kernel_2.0_0.1 kernel_2.0_1.0 extra_shared_2 extra_shared_8 '
    'extra_separate forest_shared_2 forest_shared_8 forest_separate transfer_neighbors_32 '
    'transfer_neighbors_128 transfer_forest transfer_local_forest transfer_local_neighbors tabdpt '
    'tabicl kumo transfer_tabdpt transfer_tabicl cytovi another sparse'
).split()


def test_method_order_and_reserved_labels():
    score.check_names(NAMES)
    for index, name in [
        (0, 'unknown'),
        (37, 'bad'),
        (38, 'specialist'),
        (39, 'a+b'),
        (39, '25:model'),
        (39, '75:model'),
        (39, 'uk:model'),
        (39, 'kumo'),
        (39, ''),
        (-1, 'other'),
    ]:
        bad = NAMES.copy()
        bad[index] = name
        with pytest.raises(ValueError):
            score.check_names(bad)


def test_all_mixture_weights_against_direct_six_marker_scores(tmp_path):
    rng = np.random.default_rng(59)
    paths = [tmp_path / f'id{i}.npz' for i in range(4)]
    panels = {
        p: (np.sort(rng.random((len(NAMES), 5, 6, 64), dtype='f4'), axis=-1), rng.integers(0, 40, (5, 6)))
        for p in paths
    }
    panels[paths[1]][1][0, 3] = 9000
    pools = ['9', '10', '9', '9']
    study = score.measure(paths, pools, NAMES, panels.__getitem__, draws=64, marker_draws=32)
    pairs = list(combinations(range(40), 2))
    expected = (
        NAMES[:-1]
        + [prefix + NAMES[a] + '+' + NAMES[b] for prefix in ('', '25:', '75:') for a, b in pairs]
        + ['sparse']
    )
    assert study['methods'] == expected and study['donors'] == [p.stem for p in paths]
    assert study['pools'] == pools and study['grid_overflow'][1] == [0, 0, 0, 1, 0, 0]
    assert study['primary']['competitors'] == 2380
    assert study['unweighted']['competitors'] == 820
    assert study['conventional']['competitors'] == 780
    assert study['single']['competitors'] == 40
    assert set(study['median_singles']['every_fixed_rival']) == set(NAMES[:-1])
    assert set(study['primary']['every_fixed_rival']) == set(expected[:-1])
    assert all(v['draws'] == 32 for v in study['by_marker'].values())
    assert set(study['by_marker']) == {'CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA'}
    generator = np.random.default_rng(20261214213)
    for i, (predictions, truth) in enumerate(panels.values()):
        np.testing.assert_array_equal(
            study['shuffle_scores'][i], permuted_scores(predictions[-1], truth, generator)
        )
    cdf, y = panels[paths[0]]
    left, right = np.array(pairs).T
    for marker in range(6):
        forecasts = cdf[:, :, marker].astype(float)
        expected_cdf = np.concatenate(
            [
                forecasts[:-1],
                *(w * forecasts[left] + (1 - w) * forecasts[right] for w in (0.5, 0.25, 0.75)),
                forecasts[-1:],
            ]
        )
        direct = ((expected_cdf - (y[:, marker, None] <= GRID[:-1])) ** 2 @ WIDTHS).mean(1)
        np.testing.assert_allclose(study['marker_scores'][0][marker], direct, rtol=0, atol=2e-14)
    losses = np.asarray(study['scores'])
    np.testing.assert_allclose(losses, np.mean(study['marker_scores'], axis=1))
    counts = np.random.default_rng(213).multinomial(4, [0.25] * 4, 64)
    sampled = counts @ losses / 4
    stats = study['primary']
    assert stats['seed'] == 213 and stats['serial_alpha'] == 0.05 / (213 * 214)
    gains = sampled[:, :-1].min(1) - sampled[:, -1]
    fixed = stats['every_fixed_rival'][expected[1000]]
    for label, q in [('95', 0.025), ('97_5', 0.0125), ('99_375', 0.003125)]:
        np.testing.assert_allclose(stats['interval' + label], np.quantile(gains, [q, 1 - q]), atol=1e-14)
        np.testing.assert_allclose(
            fixed['interval' + label], np.quantile(sampled[:, 1000] - sampled[:, -1], [q, 1 - q]), atol=1e-14
        )
    p = (1 + (np.mean(study['shuffle_scores'], axis=0) <= losses[:, -1].mean() + 1e-12).sum()) / 1001
    assert study['assignment']['permutation_p'] == p


def test_identical_forecasts_for_all_cells_tie_every_assignment(tmp_path):
    rng = np.random.default_rng(42)
    paths = [tmp_path / f'id{i}.npz' for i in range(3)]
    panels = {}
    for path in paths:
        cdf = np.sort(rng.random((len(NAMES), 73, 6, 64), dtype='f4'), axis=-1)
        cdf[-1] = cdf[-1, 0]
        panels[path] = cdf, rng.integers(24, size=(73, 6))
    study = score.measure(paths, ['a', 'b', 'a'], NAMES, panels.__getitem__, draws=32, marker_draws=16)
    assert study['assignment']['permutation_p'] == 1


def test_whole_batch_omission_reselects_the_best_rival():
    scores = np.array([[0.2, 0.9, 0.3], [0.4, 0.8, 0.2], [0.6, 0.7, 0.1], [0.8, 0.1, 0.4]])
    result = score.batch_sensitivity(scores, ['a', 'b', 'sparse'], ['9', '9', '9', '10'], 128)
    assert result['batches'] == ['10', '9'] and result['sizes'] == [1, 3]
    assert result['unit'] == 'batch' and result['caution'] == 'very few batches'
    assert result['donors'] == 2 and result['winner'] == 'b' and result['rank'] == 1
    np.testing.assert_allclose(result['leave_one_gain'], [0.2, -0.3])
    assert result['gain'] == pytest.approx(0.15)
    assert result['percent'] == pytest.approx(100 / 3)
    n = np.random.default_rng(213).multinomial(2, [0.5, 0.5], 128)
    pooled = n @ np.array([scores[3], scores[:3].mean(0)]) / 2
    delta = pooled[:, :-1].min(1) - pooled[:, -1]
    np.testing.assert_allclose(result['interval97_5'], np.quantile(delta, [0.0125, 0.9875]))
    with pytest.raises(ValueError):
        score.batch_sensitivity(scores, ['a', 'b', 'sparse'], ['only'] * 4, 32)


def test_verify_final_cli_and_raw_query_alignment(tmp_path):
    for folder in ('calibration', 'final', 'outcomes'):
        (tmp_path / folder).mkdir()
    path = tmp_path / 'calibration' / 'mock.npz'
    ids = np.arange(768)
    np.savez(path, ids=ids)
    cdf = np.full((2, 768, 6, 64), 0.25, dtype='f4')
    bank = dict(
        methods=['rival', 'sparse'],
        entries={'mock': sha256(cdf.tobytes()).hexdigest()},
        cli={'mock': sha256(cdf[-1].tobytes()).hexdigest()},
    )
    final = tmp_path / 'final' / path.name
    np.savez(final, source=sha256(path.read_bytes()).hexdigest(), names=bank['methods'], cdf=cdf, ids=ids)
    out = tmp_path / 'outcomes' / path.name
    y = np.ones((768, 6), dtype='i4')
    np.savez(out, ids=ids, y=y)
    predictions, actual = score.read_panel(tmp_path, path, bank)
    np.testing.assert_array_equal(predictions, cdf)
    np.testing.assert_array_equal(actual, y)
    for field in ('entries', 'cli'):
        altered = dict(bank, **{field: {'mock': '0' * 64}})
        with pytest.raises(ValueError):
            score.read_panel(tmp_path, path, altered)
    for wrong in (y.astype(float), y[:, :-1], -y):
        np.savez(out, ids=ids, y=wrong)
        with pytest.raises(ValueError):
            score.read_panel(tmp_path, path, bank)
    np.savez(out, ids=ids[::-1], y=y)
    with pytest.raises(ValueError):
        score.read_panel(tmp_path, path, bank)
    cdf[0, 0, 0, 0] = 1.0
    bank['entries']['mock'] = sha256(cdf.tobytes()).hexdigest()
    np.savez(final, source=sha256(path.read_bytes()).hexdigest(), names=bank['methods'], cdf=cdf, ids=ids)
    with pytest.raises(ValueError):
        score.load_forecast(tmp_path, path, bank)


def sealed(root):
    for folder in ('calibration', 'final', 'outcomes'):
        (root / folder).mkdir()
    banks, rows = {}, []
    for site in ('Stanford', 'Berlin'):
        entries, donors = {}, {}
        for i in reversed(range(15)):
            token = f'{site}-{i:016x}'
            for folder in ('calibration', 'final', 'outcomes'):
                (root / folder / (token + '.npz')).touch()
            donors[token] = dict(
                pool=str(i % 2),
                batch=str(i % 2),
                source_key=f'S{i}',
                calibration_sha256=sha256(b'').hexdigest(),
            )
            entries[token] = 'a' * 64
        roster = root / f'{site}.json'
        roster.write_text(json.dumps(dict(site=site, initial=17, eligible=15, donors=donors)))
        bank = root / f'{site}_bank.json'
        bank.write_text(json.dumps(dict(nominee='sparse', methods=NAMES, entries=entries, cli=entries)))
        banks[site] = sha256(bank.read_bytes()).hexdigest()
        rows.append(f'{banks[site]}  {bank.name}\n')
    manifest = ''.join(rows)
    (root / 'issued.sha256').write_text(manifest)
    (root / 'issued.json').write_text(
        json.dumps(dict(stage='issued', release=sha256(manifest.encode()).hexdigest()))
    )
    (root / 'authorized.json').write_text(json.dumps(dict(verified=True, utc='test', banks=banks)))


@pytest.mark.parametrize(
    'bad', ['bank', 'issued', 'batch', 'source', 'approval', 'packet', 'changed_methods']
)
def test_complete_registration_before_outcome_access(tmp_path, bad):
    sealed(tmp_path)
    _, _, banks, rosters = score.preflight(tmp_path)
    assert banks['Berlin']['methods'] == NAMES
    paths, pools = rosters['Stanford']
    assert paths[0].stem == 'Stanford-0000000000000000' and pools == ['0', '1'] * 7 + ['0']
    if bad in ('batch', 'source'):
        roster = tmp_path / 'Berlin.json'
        record = json.loads(roster.read_text())
        first = next(iter(record['donors'].values()))
        first['source_key' if bad == 'source' else 'batch'] = 'S1' if bad == 'source' else 'new'
        roster.write_text(json.dumps(record))
    elif bad == 'issued':
        (tmp_path / 'issued.json').write_text('{"release":"bad"}')
    elif bad == 'approval':
        (tmp_path / 'authorized.json').write_text('{"banks":{}}')
    elif bad == 'packet':
        next((tmp_path / 'outcomes').glob('Berlin-*.npz')).unlink()
    else:
        bank = tmp_path / 'Berlin_bank.json'
        entry = json.loads(bank.read_text())
        entry['methods'][-2] = 'other'
        bank.write_text(json.dumps(entry))
        if bad == 'changed_methods':
            auth = tmp_path / 'authorized.json'
            receipt = json.loads(auth.read_text())
            before = receipt['banks']['Berlin']
            receipt['banks']['Berlin'] = after = sha256(bank.read_bytes()).hexdigest()
            auth.write_text(json.dumps(receipt))
            manifest = tmp_path / 'issued.sha256'
            manifest.write_text(manifest.read_text().replace(before, after))
            issued = dict(stage='issued', release=sha256(manifest.read_bytes()).hexdigest())
            (tmp_path / 'issued.json').write_text(json.dumps(issued))
    with pytest.raises((AssertionError, ValueError)):
        score.preflight(tmp_path)


def test_report_preserves_output_and_batch_warning(tmp_path):
    scores = np.array([[0.6, 0.3], [0.3, 0.4], [0.4, 0.2]])
    stats = score.compare(scores, ['a', 'sparse'], 32)
    batch = score.batch_sensitivity(scores, ['a', 'sparse'], ['a', 'b', 'b'], 32)
    entry = dict.fromkeys(
        ('primary', 'single', 'unweighted', 'conventional', 'median_singles', 'assignment'), stats
    )
    entry.update(batch=batch, by_marker=dict.fromkeys(score.TARGETS, stats), donors=list(range(15)))
    report = score.report({'Stanford': entry, 'Berlin': entry}, {}, {})
    assert report['primary_sites'] == ['Stanford', 'Berlin'] and report['secondary_sites'] == []
    assert report['claim_eligible_by_size'] and report['protocol'] == 213
    assert 'coefficients_sha256' not in report
    dest = tmp_path / 'scores.json.gz'
    score.save(report, dest)
    score.save(json.loads(gzip.decompress(dest.read_bytes())), dest)
    with (tmp_path / 'scores.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 26
    assert sum(r['endpoint'] == 'batch' and r['independent_units'] == '2' for r in rows) == 2
    with pytest.raises(ValueError):
        score.save(dict(report, issued={'other': 1}), dest)


def test_undefined_relative_contrast_preserves_absolute_losses():
    for rival in ([0.0, 0.0], [0.0, 0.4]):
        stats = score.compare(np.column_stack((rival, [0.1, 0.2])), ['perfect', 'sparse'], 64)
        assert stats['percent_uncertainty'] is None
        assert (stats['percent'] is None) == (sum(rival) == 0.0)
        row = score.summary_row('Stanford', 'CD4', stats)
        assert row['gain'] == stats['gain']
        assert row['lower_pct_97_5'] is None and row['passes_0pct_lower_97_5'] is None
        json.dumps(stats, allow_nan=False)


def test_assignment_rule_requires_both_bounds_and_permutation():
    for lower, p, passes in [(0.001, 0.025, True), (0.001, 0.026, False), (0.0, 0.001, False)]:
        stats = score.compare(np.array([[0.4, 0.15], [0.3, 0.2]]), ['random', 'sparse'], 32)
        stats.update(interval97_5=[lower, 0.5], permutation_p=p)
        assert score.summary_row('Berlin', 'assignment', stats)['assignment_passes'] is passes
