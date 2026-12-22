"""Synthetic residuals for checking the continuous competitor diagnostic."""
import gzip
import json
from itertools import combinations

import numpy as np
import pytest

from scripts import repeat_external_continuous as study


def archive(errors, nominee='matched'):
    n, m, _ = errors.shape
    names = [f'm{i}' for i in range(m-1)]
    labels = names.copy()
    columns = [errors[:, i] for i in range(m-1)]
    for tag, w in [('', .5), ('25:', .25), ('75:', .75)]:
        for i, j in combinations(range(m-1), 2):
            labels.append(tag + names[i] + '+' + names[j])
            columns.append(w * errors[:, i] + (1-w) * errors[:, j])
    labels.append(nominee)
    scores = np.stack([(v*v).sum(1) for v in [*columns, errors[:, -1]]], axis=1)
    means = scores.mean(0)
    best = int(means[:-1].argmin())
    return dict(methods=labels, donors=[f'id{i}' for i in range(n)], pools=['A', 'B']*(n//2),
                scores=scores.tolist(), primary=dict(winner=labels[best], competitors=len(labels)-1,
                rival_loss=means[best], loss=means[-1], rank=1+int((means < means[-1]).sum())))


def test_off_grid_winner_changes_sign_and_competes_against_the_nominee():
    errors = np.array([[[4., 1.], [-1., 1.], [6., 3.], [.1, 1.]]]*4)
    stats = study.assess(archive(errors), 219, draws=64)
    assert stats['grid']['winner'] == '25:m0+m1'
    assert stats['grid']['gain'] > 0 and stats['gain'] < 0
    assert stats['grid']['percent'] == pytest.approx(100*(1.0625 - 1.01)/1.0625)
    assert stats['pair'] == ['m0', 'm1']
    assert stats['weight_first'] == pytest.approx(.2)
    assert stats['rival_loss'] == pytest.approx(1.)
    assert stats['interval97_5'] == pytest.approx([-.01, -.01])
    assert stats['percent_uncertainty']['interval97_5'] == pytest.approx([-1., -1.])
    assert stats['losses'] == 4 and stats['wins'] == stats['ties'] == 0


def test_refit_and_reselect_across_participants_against_direct_residuals():
    errors = np.random.default_rng(42).normal(size=(6, 6, 2))
    stats = study.assess(archive(errors), 220, draws=101, chunk=11)
    counts = np.random.default_rng(220).multinomial(6, [1/6]*6, 101)
    candidate = (errors[:, -1]**2).sum(1)
    fitted, winners = [], set()
    for count in counts:
        options = {}
        for i, j in combinations(range(5), 2):
            left, right = errors[:, i], errors[:, j]
            direction = left-right
            weight = np.clip(-np.sum(count[:, None]*direction*right) /
                             np.sum(count[:, None]*direction**2), 0., 1.)
            options[i, j] = np.sum(count[:, None]*(right + weight*direction)**2) / 6
        fitted.append(min(options.values()))
        winners.add(min(options, key=options.get))
    assert len(winners) > 1
    difference = fitted - counts @ candidate / 6
    np.testing.assert_allclose(stats['interval97_5'], np.quantile(difference, [.0125, .9875]))
    np.testing.assert_allclose(stats['percent_uncertainty']['interval97_5'],
                               np.quantile(100*difference/fitted, [.0125, .9875]))
    i, j = (int(k[1:]) for k in stats['pair'])
    w = stats['weight_first']
    gains = ((w*errors[:, i]+(1-w)*errors[:, j])**2).sum(1)-candidate
    np.testing.assert_allclose(stats['donor_gains_vs_point_rival'], gains)
    assert stats['wins'] == int((gains > 0).sum())


@pytest.mark.parametrize('constant', [0., .7])
def test_identical_distributions_and_ties(constant):
    row = archive(np.full((4, 4, 2), constant))
    stats = study.assess(row, 221, draws=19)
    assert stats['ties'] == 4 and stats['wins'] == stats['losses'] == 0
    assert stats['pair'] == ['m0', 'm1']
    assert stats['gain'] == pytest.approx(0., abs=1e-14)
    assert (stats['percent_uncertainty'] is None) == (constant == 0.)
    json.dumps(stats, allow_nan=False)


def test_endpoint_is_eligible():
    stats = study.assess(archive(np.array([[[1.], [2.], [0.]]]*4)), 219, draws=32)
    assert stats['weight_first'] == 1 and stats['wins'] == 4
    assert stats['rival_loss'] == 1.


def test_impossible_midpoint_with_consistent_quarter_losses():
    # A and B have norms 1 and 2, so the distance cannot be zero.
    row = archive(np.array([[[1.], [2.], [0.]]]*4))
    for scores in row['scores']:
        scores[2:5] = [2.5, 3.25, 1.75]
    with pytest.raises(ValueError):
        study.assess(row, 219, draws=8)


@pytest.mark.parametrize('bad', ['25:m0+m1', '75:m0+m1', 'm0+m1', 'order', 'nominee', 'primary'])
def test_inconsistent_grid_is_rejected(bad):
    row = archive(np.ones((4, 4, 1)))
    if bad == 'order':
        row['methods'][1], row['methods'][2] = row['methods'][2], row['methods'][1]
    elif bad == 'nominee':
        row['methods'][-1] = 'm0'
    elif bad == 'primary':
        row['primary']['rival_loss'] += .1
    else:
        row['scores'][1][row['methods'].index(bad)] += .1
    with pytest.raises(ValueError):
        study.assess(row, 219, draws=8)


def test_archive_order_and_protocol_identity(tmp_path):
    paths = []
    for protocol in (219, 220, 221):
        nominee = 'pattern' if protocol == 221 else 'matched'
        row = archive(np.ones((4, 4, 1)), nominee)
        path = tmp_path / f'{protocol}.json.gz'
        report = dict(protocol=protocol, nominee=nominee, sites=dict(CAVA=row, Immuno=row))
        path.write_bytes(gzip.compress(json.dumps(report).encode()))
        paths.append(path)
    summary = study.run(paths, draws=16)
    assert summary['supplementary'] and summary['draws'] == 16
    assert summary['comparisons']['221']['sites']['Immuno']['seed'] == 221
    with pytest.raises(ValueError):
        study.run(paths[::-1], draws=16)
