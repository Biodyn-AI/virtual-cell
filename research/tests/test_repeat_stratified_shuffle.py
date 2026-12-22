import gzip
import hashlib
import json

import numpy as np
import pytest

from scripts import repeat_panel_audit
from scripts import repeat_stratified_shuffle as shuffle
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_score import GRID, WIDTHS


@pytest.mark.parametrize('site,prefixes', [
    ('NIH', ('B2/1/', 'B2/2/', 'B3/1/')),
    ('Xvir', ('XVIR1-POOL-SCG1_', 'XVIR1-POOL-SCG2_', 'XVIR1-POOL-SCG3_')),
])
def test_strata_respect_channel_library_and_only_visible_depth(site, prefixes):
    a, b, c = prefixes
    ids = np.array([prefix+str(i) for i, prefix in enumerate([a, a, a, b, c, b])])
    visible = np.zeros((6, 20), dtype='i4')
    visible[:, 0] = [32, 38, 39, 32, 33, 30]
    visible[-1, -1] = 2
    groups = shuffle.strata(site, ids, visible)
    assert sorted(map(list, groups)) == [[0, 1], [2], [3, 5], [4]]
    for bad in (['bad'] + list(ids[1:]), [ids[1]] + list(ids[1:])):
        with pytest.raises(ValueError):
            shuffle.strata(site, bad, visible)
    visible[0] = 0
    with pytest.raises(ValueError):
        shuffle.strata(site, ids, visible)


def test_cross_products_match_direct_profile_permutations_and_exact_expected_loss():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((5, 7, len(GRID)-1)), axis=-1).astype('f')
    y = rng.integers(30, size=(5, 7))
    groups = [np.array([0, 3]), np.array([1, 4]), np.array([2])]
    matched, losses, expected, moved = shuffle.permuted(cdf, y, groups, np.random.default_rng(2))

    def direct(order):
        truth = y[order, :, None] <= GRID[:-1]
        return (np.square(cdf.astype(float)-truth) @ WIDTHS).mean()

    possible = np.array([direct([0, 1, 2, 3, 4]), direct([3, 1, 2, 0, 4]),
                         direct([0, 4, 2, 3, 1]), direct([3, 4, 2, 0, 1])])
    assert len(losses) == 1000
    assert matched == pytest.approx(possible[0], abs=1e-12)
    assert expected == pytest.approx(possible.mean(), abs=1e-12)
    assert np.abs(losses[:, None]-possible).min(1).max() < 1e-12
    assert np.abs(losses[:, None]-possible).min(0).max() < 1e-12
    permutation = np.abs(losses[:, None]-possible).argmin(1)
    assert moved == np.array([0, 2, 2, 4])[permutation].sum()
    fixed = [np.array([i]) for i in range(5)]
    unchanged = shuffle.permuted(cdf, y, fixed, np.random.default_rng(2))
    np.testing.assert_array_equal(unchanged[1], np.full(1000, matched))
    assert unchanged[3] == 0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def release(tmp_path, monkeypatch):
    for folder in ('outcomes', 'calibration', 'final'):
        (tmp_path/folder).mkdir()
    sizes = {'NIH': 2, 'Xvir': 2}
    monkeypatch.setattr(shuffle, 'SITES', sizes)
    monkeypatch.setattr(repeat_panel_audit, 'PARTICIPANTS', sizes)
    monkeypatch.setattr(shuffle, 'METHOD_COUNT', 2)
    methods = ['control', 'consensus']
    banks, studies = {}, {}
    for site, prefix in [('NIH', 'B2/1/'), ('Xvir', 'XVIR1-POOL-SCG1_')]:
        donors, entries = {}, {}
        for i in range(2):
            key = f'{site}-{i}'
            ids = np.array([prefix+f'{i}-{j}' for j in range(768)])
            query = np.ones((768, 20), dtype='i4')
            path = tmp_path/'calibration'/(key+'.npz')
            np.savez(path, query=query, ids=ids, reference_ids=np.arange(128).astype(str))
            donors[key] = dict(calibration_sha256=digest(path))
            y = np.broadcast_to(np.arange(768, dtype='i4')[:, None] % 2, (768, 7))
            np.savez(tmp_path/'outcomes'/path.name, y=y, ids=ids)
            cdf = np.stack([np.ones((768, 7, 64)), y[..., None] <= GRID[:-1]]).astype('f')
            np.savez_compressed(tmp_path/'final'/path.name, cdf=cdf, ids=ids, names=methods, source=digest(path))
            entries[key] = hashlib.sha256(cdf.tobytes()).hexdigest()
        (tmp_path/f'{site}.json').write_text(json.dumps(dict(donors=donors, site=site)))
        bank = tmp_path/f'{site}_bank.json'
        bank.write_text(json.dumps(dict(nominee='consensus', methods=methods, entries=entries)))
        banks[site] = digest(bank)
        studies[site] = dict(donors=sorted(donors), methods=methods, scores=[[.5, 0.]]*2,
                             primary=dict(donors=2, competitors=1, loss=0.))
    auth = dict(banks=banks)
    (tmp_path/'authorized.json').write_text(json.dumps(auth))
    manifest = tmp_path/'issued.sha256'
    manifest.write_text(digest(tmp_path/'NIH_bank.json')+'  NIH_bank.json\n')
    issued = dict(release=digest(manifest))
    (tmp_path/'issued.json').write_text(json.dumps(issued))
    report = dict(sites=studies, authorization=auth, issued=issued, protocol=210, nominee='consensus',
                  grid=GRID.tolist(), markers=list(TARGETS))
    score = tmp_path/'score.json.gz'
    score.write_bytes(gzip.compress(json.dumps(report).encode()))
    return tmp_path, score


def test_two_scored_sites_report_paired_donor_gains_and_reproducible_p(release):
    report = shuffle.run(*release)
    for stats in report['sites'].values():
        assert stats['donors'] == 2 and stats['draws'] == 65536
        assert stats['permutation_p'] == 1/1001
        assert stats['interval95'][0] > 0
        assert stats['expected_shuffled_loss'] == pytest.approx(.5*np.log(2))
        assert stats['cells'] == stats['movable_cells'] == 2*768
        assert 0.99 < stats['fraction_moved'] < 1
        assert stats['monte_carlo_se'] > 0
        assert stats['strata'] == 2
    assert 'SCG1' not in json.dumps(report)


@pytest.mark.parametrize('fault', ['bank', 'authorization', 'score', 'incomplete', 'loss', 'ids'])
def test_require_both_released_forecasts_and_previously_scored_measurements(release, fault, monkeypatch):
    root, score = release
    if fault == 'bank':
        (root/'Xvir_bank.json').write_text('{}')
    elif fault == 'authorization':
        (root/'authorized.json').write_text('{"banks": {}}')
    elif fault == 'incomplete':
        (root/'outcomes'/'Xvir-0.npz').rename(root/'other.npz')
    elif fault == 'ids':
        path = root/'outcomes'/'NIH-0.npz'
        with np.load(path) as old:
            ids, y = old['ids'], old['y']
        np.savez(path, ids=ids[::-1], y=y)
    else:
        report = json.loads(gzip.decompress(score.read_bytes()))
        if fault == 'score':
            report['sites'].pop('Xvir')
        else:
            report['sites']['NIH']['scores'][0][-1] = .4
            report['sites']['NIH']['primary']['loss'] = .2
        score.write_bytes(gzip.compress(json.dumps(report).encode()))
    if fault != 'loss':
        monkeypatch.setattr(shuffle, 'permuted', lambda *_: pytest.fail('unverified release'))
    with pytest.raises(ValueError):
        shuffle.run(root, score)
