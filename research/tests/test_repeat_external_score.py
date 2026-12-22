"""Synthetic tests for the joint 128- and 16-reference external score release."""
import csv
import gzip
import json

import numpy as np
import pytest

from scripts import repeat_external_score as score
from scripts.repeat_sparse_replay import shuffled_scores
from scripts.repeat_sparse_score import CONVENTIONAL
from scripts.repeat_surface_score import GRID, WIDTHS


NAMES = [*CONVENTIONAL, 'control', 'candidate']


@pytest.mark.parametrize('bad', ['reordered', 'duplicate', 'pair', 'weight', 'blank', 'short'])
def test_invalid_rival_fields_fail_closed(bad):
    names = NAMES.copy()
    if bad == 'reordered':
        names[1], names[2] = names[2], names[1]
    elif bad == 'short':
        names = names[:35]
    else:
        names[-2] = dict(duplicate=names[0], pair='a+b', weight='25:a', blank=' ')[bad]
    with pytest.raises(ValueError):
        score.check_names(names)


@pytest.mark.parametrize('budget,protocol', [('full', 219), ('short', 220)])
def test_rival_reselection_and_zero_loss_handling(budget, protocol):
    losses = np.array([[.4, .9, .4], [.9, .4, .4], [.1, .7, .4], [.7, .1, .4]])
    saved = score.compare(losses, ['a', 'b', 'c'], 128, True, budget=budget)
    assert saved['seed'] == protocol and saved['serial_alpha'] == .05/(protocol*(protocol+1))
    assert saved['interval97_5'][0] < 0 < saved['interval97_5'][1]
    assert set(saved['every_fixed_rival']) == {'a', 'b'}
    perfect = score.compare(np.zeros((3, 2)), ['a', 'b'], 16, budget=budget)
    assert perfect['percent'] is None and perfect['percent_uncertainty'] is None
    json.dumps(perfect, allow_nan=False)


def test_joint_replication_requires_both_bounds_and_assignment_independent_of_serial():
    primary = dict(interval97_5=[.002, .003], serial_bootstrap_lower=-.001)
    assignment = dict(interval97_5=[.001, .002], permutation_p=.025)
    assert score.replication(15, 2, primary, assignment)
    assert not score.replication(14, 2, primary, assignment)
    assert not score.replication(15, 1, primary, assignment)
    assert not score.replication(15, 2, dict(primary, interval97_5=[0., .002]), assignment)
    assert not score.replication(15, 2, primary, dict(assignment, interval97_5=[0., .001]))
    assert not score.replication(15, 2, primary, dict(assignment, permutation_p=.0251))


@pytest.mark.parametrize('budget,protocol,refs', [('full', 219, 128), ('short', 220, 16)])
def test_all_mixtures_batches_assignment_and_archive(tmp_path, budget, protocol, refs):
    rng = np.random.default_rng(42)
    panels = {tmp_path/f'x{i}.npz': (np.sort(rng.random((len(NAMES), 8, 6, 64), dtype='f4'), axis=-1),
                                     rng.integers(30, size=(8, 6))) for i in range(4)}
    for cdf, y in panels.values():
        y[0, 0] = 9000
    saved = score.measure(list(panels), ['B', 'A', 'B', 'B'], NAMES, panels.__getitem__,
                          budget=budget, draws=64, marker_draws=32)
    assert saved['batch']['sizes'] == [1, 3] and saved['batch']['batches'] == ['A', 'B']
    assert saved['methods'][-1] == 'candidate' and sum('candidate' in k for k in saved['methods']) == 1
    assert saved['grid_overflow'] == [[1, 0, 0, 0, 0, 0]] * 4
    assert not saved['replication_eligible']
    for endpoint, count in dict(primary=2380, unweighted=820, single=40, conventional=780,
                                assignment=1, batch=2380, median_singles=40).items():
        stats = saved[endpoint]
        assert stats['competitors'] == count and stats['seed'] == protocol
    assert all(v['draws'] == 32 and v['competitors'] == 2380 for v in saved['by_marker'].values())
    assert len(saved['primary']['every_fixed_rival']) == 2380
    held = np.asarray(saved['scores'])
    remaining = held[[0, 2, 3]].mean(0)
    assert saved['batch']['leave_one_gain'][0] == pytest.approx(remaining[:-1].min() - remaining[-1])
    rng = np.random.default_rng(20261215000 + protocol)
    for i, (cdf, y) in enumerate(panels.values()):
        np.testing.assert_allclose(saved['shuffle_scores'][i], shuffled_scores(cdf[-1], y, GRID, rng),
                                   atol=1e-12, rtol=0.)
        for weight, tag in [(.25, '25:'), (.5, ''), (.75, '75:')]:
            prediction = weight * cdf[0].astype(float) + (1-weight) * cdf[-2].astype(float)
            actual = ((prediction - (y[..., None] <= GRID[:-1]))**2).mean(0) @ WIDTHS
            column = saved['methods'].index(tag + 'marginal+control')
            np.testing.assert_allclose(np.asarray(saved['marker_scores'][i])[:, column], actual,
                                       rtol=0., atol=1e-12)
    report = score.report({'CAVA': saved, 'Immuno': saved}, {}, {}, budget)
    assert report['protocol'] == protocol and report['reference_cells'] == refs
    assert report.get('secondary_to') == (219 if budget == 'short' else None)
    assert not report['claim_eligible_by_size'] and not report['replication_eligible']
    assert report['serial_passes'] == saved['serial_passes']
    path = tmp_path / 'scores.json.gz'
    score.save(report, path)
    assert json.loads(gzip.decompress(path.read_bytes())) == report
    table = tmp_path / 'scores.csv'
    rows = list(csv.DictReader(table.read_text().splitlines()))
    assert len(rows) == 26 and {row['site'] for row in rows} == {'CAVA', 'Immuno'}
    assert all(row['nominee'] == 'candidate' and float(row['alpha']) == .05/(protocol*(protocol+1))
               for row in rows)
    table.write_text('different')
    with pytest.raises(ValueError):
        score.save(report, path)


def test_assignment_ties_are_included_and_no_positive_claim(tmp_path):
    paths = [tmp_path / f'x{i}.npz' for i in range(15)]
    cdf = np.ones((len(NAMES), 4, 6, 64), dtype='f4')
    saved = score.measure(paths, ['A']*7 + ['B']*8, NAMES, lambda _: (cdf, np.zeros((4, 6))),
                          budget='short', draws=16, marker_draws=8)
    assert saved['assignment']['permutation_p'] == 1.
    assert not saved['replication_eligible'] and not saved['serial_passes']


def test_both_budgets_are_validated_before_requested_outcomes(tmp_path, monkeypatch):
    names = {'full': NAMES, 'short': NAMES[:-1] + ['different']}
    called = []

    def authorize(sources, root):
        called.append((sources, root))
        return {site: {site + '-a': {}} for site in ('CAVA', 'Immuno')}

    monkeypatch.setattr(score.packets, 'authorize', authorize)
    (tmp_path / 'issued.json').write_text(json.dumps({'stage': 'issued'}))
    (tmp_path / 'authorized.json').write_text('{}')
    for budget in names:
        (tmp_path / budget).mkdir()
        for site in ('CAVA', 'Immuno'):
            bank = dict(methods=NAMES, nominee=NAMES[-1], entries={site + '-a': ''})
            (tmp_path / budget / (site + '_bank.json')).write_text(json.dumps(bank))
    with pytest.raises(ValueError, match='method'):
        score.preflight(tmp_path / 'sources', tmp_path, 'full', names)
    assert called == [(tmp_path / 'sources', tmp_path)]
