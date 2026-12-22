import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_short_replication as study


def sample(site='Miami', protocol=218):
    names = study.METHODS[protocol]
    donors = [f'{site}-{i:016x}' for i in range(3)]
    marker = np.full((3, 6, len(names)), 2.)
    marker[:, :, names.index('reliability')] = 1.
    marker[0, :, names.index('kumo')] = .6
    marker[:, :, names.index('kumo+cytovi')] = [1.2] * 6
    if protocol == 218:
        marker[:, :, names.index('25:kumo+reliability')] = .8
        marker[:, :, names.index('fixed16')] = .9
    return dict(donors=donors, methods=names.copy(), marker_scores=marker, scores=marker.mean(1))


def test_reorder_by_name_retains_old_field_and_excludes_all_candidate_pairs():
    row = sample()
    common, comparisons = study.compare(row, 218, draws=64)
    assert common.shape == (3, 6, 8401)
    np.testing.assert_array_equal(common[:, :, -1], 1.)
    np.testing.assert_array_equal(common[:, :, study.METHODS[215].index('kumo')],
                                  row['marker_scores'][:, :, row['methods'].index('kumo')])
    assert comparisons['common']['competitors'] == 8400
    assert comparisons['single']['competitors'] == 75
    assert comparisons['conventional']['competitors'] == 780
    assert comparisons['conventional']['winner'] == 'kumo+cytovi'
    assert comparisons['expanded']['competitors'] == 9088
    assert comparisons['expanded']['winner'] == 'fixed16'
    assert comparisons['inclusive']['competitors'] == 9322
    assert comparisons['inclusive']['winner'] == '25:kumo+reliability'
    assert comparisons['inclusive']['wins'] == 0
    assert comparisons['single']['wins'] == 2


def test_earlier_comparison_uses_same_nominee_and_reselects():
    _, summaries = study.compare(sample('Berlin', 215), 215, draws=1000)
    assert set(summaries) == {'common', 'single', 'conventional'}
    summary = summaries['common']
    assert summary['rank'] == 1 and summary['wins'] == 3
    assert summary['loss'] == 1 and summary['seed'] == 219
    assert summary['serial_alpha'] == .05 / (219 * 220)
    assert summary['serial_bootstrap_lower'] < 0
    for level in ('95', '97_5', '99_375'):
        key = 'interval' + level
        assert summary[key][0] < 0 < summary[key][1]
        assert summary['percent_uncertainty'][key][0] < 0


@pytest.mark.parametrize('bad', ['donors', 'methods', 'misalignment', 'markers', 'nan'])
def test_invalid_order_or_scores_rejected(bad):
    row = sample()
    if bad == 'donors':
        row['donors'].reverse()
    elif bad == 'methods':
        row['methods'][2] = row['methods'][3]
    elif bad == 'misalignment':
        row['scores'] = row['scores'][::-1]
    elif bad == 'markers':
        row['marker_scores'] = row['marker_scores'][:, :-1]
    else:
        row['marker_scores'][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        study.compare(row, 218, draws=8)


def test_archive_must_match_recovery_and_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / 'results'
    folder.mkdir()
    path = folder / 'repeat_short_scores.json.gz'
    path.write_bytes(gzip.compress(json.dumps(dict(protocol=215, reference_cells=128)).encode()))
    recovery = folder / 'repeat_short_recovery.json'
    key = 'results/' + path.name
    recovery.write_text(json.dumps({'outputs_sha256': {key: sha256(path.read_bytes()).hexdigest()}}))
    with pytest.raises(ValueError, match='budget'):
        study.load(215)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest'):
        study.load(215)


def test_joint_replay_uses_original_candidate_and_identical_oracle_rosters(monkeypatch):
    # Identical individual forecasts and midpoints give known exact convex optima.
    def synthetic(protocol):
        rows = {}
        for site in study.SIZES[protocol]:
            row = sample(site, protocol)
            row['marker_scores'].fill(2.)
            row['marker_scores'][:, :, row['methods'].index('reliability')] = 1.
            row.update(scores=row['marker_scores'].mean(1), pools=['a', 'a', 'b'])
            rows[site] = row
        return rows, {str(protocol): 'synthetic'}

    original = study.compare
    monkeypatch.setattr(study, 'load', synthetic)
    monkeypatch.setattr(study, 'compare', lambda row, p: original(row, p, draws=20))
    monkeypatch.setattr(study, 'DRAWS', 20)
    output = study.run()
    assert len(output['sites']) == 4 and len(output['verified']) == 2
    for scope in ('one_vector', 'per_target'):
        pooled = output['hindsight'][scope]['primary_pooled']
        assert pooled['donors'] == 12
        for field in ('conventional', 'original'):
            assert pooled[field]['wins'] == 12
            assert pooled[field]['percent'] == pytest.approx(50.)
    json.dumps(output, allow_nan=False)
