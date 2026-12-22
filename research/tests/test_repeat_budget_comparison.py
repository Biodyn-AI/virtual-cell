import gzip
import json

import numpy as np
import pytest

from scripts import repeat_budget_comparison as budgets


def test_direct_comparisons_pair_people_and_use_ratio_of_means():
    full = {'sparse': [1., 2., 4.]}
    short = {'limited': [4., 4., 5.], 'anchored': [2., 6., 3.], 'reliability': [2., 3., 4.]}
    contrasts = budgets.paired(full, short, draws=256)
    assert set(contrasts) == {'limited', 'anchored', 'sparse'}
    weights = np.random.default_rng(215).multinomial(3, [1/3]*3, size=256)
    for label, stats in contrasts.items():
        rival = {**full, **short}[label]
        assert stats['equal_input'] == (label != 'sparse')
        assert stats['percent'] == pytest.approx(100 * (1 - 9 / sum(rival)))
        gains = [100 * (1 - np.dot(w, short['reliability']) / np.dot(w, rival)) for w in weights]
        np.testing.assert_allclose(stats['percent_uncertainty']['interval97_5'],
                                   np.quantile(gains, [.0125, .9875]), atol=1e-12)
    unequal = contrasts['sparse']
    assert unequal['cost_percent'] == pytest.approx(200/7)
    for level, bounds in unequal['percent_uncertainty'].items():
        assert unequal['cost_percent_uncertainty'][level] == [-bounds[1], -bounds[0]]


def test_zero_rival_preserves_absolute_difference():
    short = {'limited': [1., 1.], 'anchored': [2., 2.], 'reliability': [1., 1.]}
    stats = budgets.paired({'sparse': [0., 0.]}, short, draws=32)['sparse']
    assert stats['gain'] == -1
    assert stats['cost_percent'] is stats['cost_percent_uncertainty'] is None


@pytest.fixture
def reports():
    rosters = {}
    report = dict(protocol=215, nominee='reliability', secondary_to=213, reference_cells=16,
                  markers=list(budgets.TARGETS), grid=budgets.GRID.tolist(), sites={})
    for site in budgets.SITES:
        donors = {site+'-a': {'pool': '1'}, site+'-b': {'pool': '2'}}
        rosters[site] = {'donors': donors}
        report['sites'][site] = dict(donors=list(donors), pools=['1', '2'],
                                     methods=['anchored', 'limited', 'a+b', 'reliability'],
                                     scores=[[6., 4., 17., 3.], [2., 10., 19., 7.]])
    return report, rosters


def test_replay_and_named_columns(tmp_path, reports):
    report, rosters = reports
    path = tmp_path/'scores.json.gz'
    path.write_bytes(gzip.compress(json.dumps(report).encode()))
    replay = dict(protocol=215, nominee='reliability', score_sha256=budgets.digest(path))
    (tmp_path/'replay.json').write_text(json.dumps(replay))
    extracted = budgets.load(tmp_path, path, 215, rosters)
    assert extracted['Berlin'] == {'limited': [4., 10.], 'anchored': [6., 2.], 'reliability': [3., 7.]}
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError, match='replay'):
        budgets.load(tmp_path, path, 215, rosters)


@pytest.mark.parametrize('bad', ['markers', 'grid', 'protocol', 'reference_cells', 'donors',
                                 'pools', 'methods', 'scores'])
def test_reject_misalignment(reports, bad):
    report, rosters = reports
    study = report['sites']['Stanford']
    if bad in ('protocol', 'reference_cells'):
        report[bad] = 128
    elif bad in report:
        report[bad].reverse()
    elif bad in ('methods', 'scores'):
        study[bad].pop(0)
    else:
        study[bad].reverse()
    with pytest.raises(ValueError):
        budgets.columns(report, 215, rosters)
