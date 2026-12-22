"""Family 218 tests on synthetic forecasts only."""
import csv
import gzip
import json

import numpy as np
import pytest

from scripts import repeat_reduced_replay as audit
from scripts import repeat_reduced_score as score
from scripts.repeat_sparse_replay import SHORT, marker_losses, shuffled_scores
from scripts.repeat_surface_score import median_error

NAMES = SHORT + ['fixed16', 'marker16', 'sparsity16', 'adaptive16']


def test_registration_includes_all_historical_and_new_controls():
    score.check_names(NAMES)
    methods, _ = audit.field(NAMES)
    assert len(set(methods)) == len(methods) == 9323
    assert methods[:79] == NAMES[:-1] and methods[-2:] == ['75:marker16+sparsity16', 'adaptive16']
    assert '25:reliability+fixed16' in methods and sum('adaptive16' in k for k in methods) == 1
    swapped = NAMES.copy()
    swapped[56], swapped[57] = swapped[57], swapped[56]
    for wrong in (swapped, SHORT, NAMES[:-1]+['new'], NAMES[:-3]+['test']+NAMES[-2:]):
        for validate in (score.check_names, audit.field):
            with pytest.raises(ValueError):
                validate(wrong)


def test_paired_reselection_and_fixed_comparisons():
    names = ['a', 'b', 'adaptive16']
    losses = np.array([[.9, .1, .2], [.4, .8, .3], [.2, .5, .2], [.1, .5, .5]])
    saved = score.compare(losses, names, 128, True)
    stats = audit.verify(losses, names, saved, 128, detailed=True)
    assert stats['interval97_5'] == pytest.approx(saved['interval97_5'])
    assert stats['serial_alpha'] == .05/(218*219)
    with pytest.raises(ValueError):
        audit.verify(losses, names, dict(saved, seed=215), 128, detailed=True)
    saved['every_fixed_rival']['b']['interval99_375'][0] += .2
    with pytest.raises(AssertionError):
        audit.verify(losses, names, saved, 128, detailed=True)
    del saved['every_fixed_rival']['b']
    with pytest.raises(ValueError):
        audit.verify(losses, names, saved, 128, detailed=True)


def test_perfect_or_partially_perfect_rival():
    names = ['fixed16', 'adaptive16']
    for rival in ([0., 0.], [0., .3]):
        losses = np.column_stack((rival, [.4, .6]))
        saved = score.compare(losses, names, 128)
        stats = audit.verify(losses, names, saved, 128)
        assert stats['percent_uncertainty'] is None
        assert stats['percent'] == saved['percent']


def test_independent_replay_and_output(tmp_path):
    rng = np.random.default_rng(814)
    panels = {tmp_path/f'mock{i}.npz': (np.sort(rng.random((80, 8, 6, 64), dtype='f4'), axis=-1),
                                       rng.integers(30, size=(8, 6))) for i in range(3)}
    for cdf, y in panels.values():
        y[0, 0] = 9000
        for space in ('log', 'rank', 'clr'):
            cdf[NAMES.index('neighbors_'+space+'_40')] = cdf[0]
    saved = score.measure(list(panels), ['B', 'A', 'B'], NAMES, panels.__getitem__, draws=32, marker_draws=16)
    rng = np.random.default_rng(20261214218)
    rows = [(marker_losses(cdf, y, audit.GRID), median_error(cdf, y),
             shuffled_scores(cdf[-1], y, audit.GRID, rng), (y > audit.GRID[-1]).sum(0))
            for cdf, y in panels.values()]
    verified = audit.compare(saved, NAMES, rows, draws=32, marker_draws=16)
    assert max(verified['max_absolute_deltas'].values()) < 1e-12
    assert verified['grid_overflow_by_marker'] == [3, 0, 0, 0, 0, 0]
    assert verified['batch']['sizes'] == [1, 2]
    for endpoint, count in dict(primary=9322, unweighted=3160, single=79, conventional=780,
                                assignment=1, batch=9322, median_singles=79).items():
        assert verified[endpoint]['competitors'] == count and verified[endpoint]['seed'] == 218
    assert all(v['draws'] == 16 and v['competitors'] == 9322 for v in verified['by_marker'].values())
    assert len(saved['primary']['every_fixed_rival']) == 9322
    report = score.report({'Miami': saved, 'Melbourne': saved}, {}, {})
    assert report['protocol'] == 218 and report['reference_cells'] == 16 and report['secondary_to'] == 214
    assert report['primary_sites'] == ['Miami', 'Melbourne'] and not report['claim_eligible_by_size']
    path = tmp_path/'scores.json.gz'
    score.save(report, path)
    assert json.loads(gzip.decompress(path.read_bytes())) == report
    table = tmp_path/'scores.csv'
    rows = list(csv.DictReader(table.read_text().splitlines()))
    assert len(rows) == 26 and {row['site'] for row in rows} == {'Miami', 'Melbourne'}
    assert all(row['nominee'] == 'adaptive16' and float(row['alpha']) == .05/(218*219) for row in rows)
    table.write_text('different')
    with pytest.raises(ValueError):
        score.save(report, path)
