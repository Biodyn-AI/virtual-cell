"""Synthetic family 211 releases, distributions and contrasts."""

import hashlib
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import repeat_reserve_replay as audit
from scripts.repeat_panel_replay import per_marker
from scripts.repeat_surface_score import envelope, median_error, permuted_scores


def test_uk_projection_reproduces_explicit_cdfs_in_frozen_order():
    names = ['a', 'b', 'c', 'consensus', 'population']
    weights = {'b+c': 1., 'a+c': .27, 'a+b': 0.}
    grid = np.array([0, 3, 5, 16, 200])
    y = np.array([[0, 17], [5, 3], [220, 4]])
    cdf = np.sort(np.random.default_rng(42).random((5, 3, 2, 4)), axis=-1).astype('f')
    methods, extra = audit.mixture_order(names, weights)
    assert methods == audit.columns(names)[:-1] + ['uk:b+c', 'uk:a+c', 'uk:a+b', 'population']
    assert 'consensus+a' not in methods and 'a+consensus' in methods
    counts = audit.expand(per_marker(cdf, y, grid)[None], extra)[0]
    original = list(cdf.astype(float))
    pairs = [(a+b)/2 for a, b in combinations(original[:-1], 2)]
    mixtures = [original[2], .73*original[0]+.27*original[2], original[0]]
    explicit = original[:-1]+pairs+mixtures+original[-1:]
    truth = y[..., None] <= grid[:-1]
    loss = [(((f-truth)**2) @ np.diff(np.log1p(grid))).mean(0) for f in explicit]
    np.testing.assert_allclose(counts, np.array(loss).T, rtol=0, atol=1e-13)
    for bad in ({'a+population': .1}, {'b+a': .2}, {'a+b': -.01}):
        with pytest.raises(ValueError):
            audit.mixture_order(names, bad)


def expected(loss, names, draws, detailed=False):
    return envelope(loss, names, len(names)-1, draws, seed=211, detailed=detailed,
                    alpha=.05/(211*212), two_sites=True)


def test_reselects_rival_and_checks_every_interval_deletion_and_exact_serial_allocation():
    names = ['a', 'b', 'population']
    loss = np.array([[.4, .2, .3], [.1, .7, .3], [.3, .1, .3]])
    template = expected(loss, names, 2048, True)
    verified = audit.verify(loss, names, template, 2048, detailed=True)
    counts = np.random.default_rng(211).multinomial(3, [1/3]*3, 2048)
    boot = np.repeat(np.tile(np.arange(3), 2048), counts.ravel()).reshape(2048, 3)
    margins = loss[boot].mean(1)[:, :-1].min(1) - loss[boot].mean(1)[:, -1]
    np.testing.assert_allclose(verified['interval97_5'], np.quantile(margins, [.0125, .9875]), atol=1e-14)
    np.testing.assert_allclose(verified['leave_one_gain'], [-.1, -.15, -.05], atol=1e-13)
    assert verified['winner'] == 'a' and verified['rank'] == 2
    for bad in (dict(template, serial_alpha=.05/(210*211)), dict(template, seed=210),
                dict(template, serial_bootstrap_lower=3), dict(template, every_fixed_rival={})):
        with pytest.raises((ValueError, AssertionError)):
            audit.verify(loss, names, bad, 2048, detailed=True)
    template['every_fixed_rival']['b']['interval99_375'] = [0, 2]
    with pytest.raises(AssertionError):
        audit.verify(loss, names, template, 2048, detailed=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_methods():
    singles = [f'm{i}' for i in range(94)]+['shared_only', 'depth_corrected', 'cytovi']
    singles[37], singles[64] = 'transfer_tabicl', 'compact_0.001'
    weights = {a+'+'+b: .27 for a, b in combinations(singles, 2)
               if (a, b) != ('compact_0.001', 'depth_corrected')}
    return singles, weights


def test_check_historical_order_and_retain_all_106_rivals_before_extra_candidates(tmp_path, monkeypatch):
    singles, weights = synthetic_methods()
    names = singles+['contrast', 'background', 'thinning', 'fixed_30', 'pooled_mix',
                     'ridge_mix_0.001', 'ridge_mix_0.005', 'new_mean', 'consensus', 'test', 'population']
    path = tmp_path/'weights.json'
    path.write_text(json.dumps(dict(singles=singles, second_weight=weights, protocol=210)))
    monkeypatch.setattr(audit, 'WEIGHTS', path)
    monkeypatch.setattr(audit, 'WEIGHT_HASH', digest(path))
    checked = audit.coefficients(names)
    methods, _ = audit.mixture_order(names, checked)
    assert methods[:107] == names[:-1] and methods[-1] == 'population'
    assert len(set(methods)) == 107 + 107*106//2 + 4655 + 1
    labels, positions = audit.conventional(names, methods)
    assert len(labels) == 781 and labels == [methods[k] for k in positions]
    with pytest.raises(ValueError):
        audit.coefficients(names[:105]+names[106:])
    path.write_text('{}')
    with pytest.raises(ValueError):
        audit.coefficients(names)


def release(root, newcastle=15):
    receipts, studies = {}, {}
    for folder in ('calibration', 'final', 'outcomes'):
        (root/folder).mkdir()
    for site, n in [('Newcastle', newcastle), ('MGB', 18)]:
        donors = {}
        for i in range(n):
            name = site+f'-{i:016x}'
            for folder in ('calibration', 'final', 'outcomes'):
                (root/folder/(name+'.npz')).write_bytes(b'synthetic')
            donors[name] = dict(pool=str(i), calibration_sha256=hashlib.sha256(b'synthetic').hexdigest())
        (root/f'{site}.json').write_text(json.dumps(dict(site=site, donors=donors)))
        bank = root/f'{site}_bank.json'
        bank.write_text(json.dumps(dict(nominee='population', methods=['a', 'b', 'population'],
                                        entries={name: 'b'*64 for name in donors})))
        receipts[site] = digest(bank)
        studies[site] = dict(donors=list(donors), pools=[d['pool'] for d in donors.values()])
    auth = dict(banks=receipts)
    (root/'authorized.json').write_text(json.dumps(auth))
    manifest = root/'issued.sha256'
    manifest.write_text(''.join(f'{v}  {k}_bank.json\n' for k, v in receipts.items()))
    issued = dict(release=digest(manifest))
    (root/'issued.json').write_text(json.dumps(issued))
    return dict(protocol=211, nominee='population', authorization=auth, issued=issued, sites=studies,
                markers=list(audit.TARGETS), grid=audit.GRID.tolist(), coefficients_sha256=audit.WEIGHT_HASH)


def test_rejects_complete_release_with_too_few_participants(tmp_path):
    report = release(tmp_path, newcastle=14)
    with pytest.raises(ValueError, match='participant roster'):
        audit.banks(tmp_path, report)


@pytest.mark.parametrize('bad', ['bank', 'auth', 'issued', 'pool', 'empty', 'missing', 'hash', 'roster', 'marker'])
def test_gate_requires_complete_dual_release_and_unique_processing_groups(tmp_path, bad):
    report = release(tmp_path)
    assert set(audit.banks(tmp_path, report)) == {'Newcastle', 'MGB'}
    if bad == 'bank':
        (tmp_path/'MGB_bank.json').write_text('{}')
    elif bad == 'auth':
        report['authorization']['banks'].pop('Newcastle')
    elif bad == 'issued':
        (tmp_path/'issued.sha256').write_text('different')
    elif bad in ('pool', 'empty'):
        path = tmp_path/'MGB.json'
        roster = json.loads(path.read_text())
        value = 1 if bad == 'pool' else ' NaN '
        next(iter(roster['donors'].values()))['pool'] = value
        report['sites']['MGB']['pools'][0] = value
        path.write_text(json.dumps(roster))
    elif bad == 'missing':
        next((tmp_path/'outcomes').glob('Newcastle-*.npz')).rename(tmp_path/'other.npz')
    elif bad == 'hash':
        next((tmp_path/'calibration').glob('MGB-*.npz')).write_bytes(b'changed')
    elif bad == 'roster':
        report['sites']['Newcastle']['donors'].pop()
    else:
        report['markers'].reverse()
    with pytest.raises((ValueError, AssertionError)):
        audit.banks(tmp_path, report)


def test_site_replay_reconstructs_all_panels_from_sealed_synthetic_packets(tmp_path, monkeypatch):
    names = ['a', 'b', 'population']
    methods, extra = audit.mixture_order(names, {'a+b': .27})
    monkeypatch.setattr(audit, 'conventional', lambda *_: (['a', 'population'], [0, -1]))
    bank = dict(methods=names, entries={})
    for folder in ('calibration', 'final', 'outcomes'):
        (tmp_path/folder).mkdir()
    rng = np.random.default_rng(42)
    random = np.random.default_rng(20261214211)
    markers, shuffles, medians, above = [], [], [], []
    for key in ['Newcastle-1', 'Newcastle-2', 'Newcastle-3']:
        filename = key+'.npz'
        ids = np.arange(768)
        path = tmp_path/'calibration'/filename
        np.savez(path, ids=ids, reference_ids=np.arange(768, 896))
        y = rng.integers(30, size=(768, 7))
        y[1, 0] = 2200
        np.savez(tmp_path/'outcomes'/filename, ids=ids, y=y)
        cdf = np.sort(rng.random((3, 768, 7, 64), dtype=np.float32), axis=-1)
        bank['entries'][key] = hashlib.sha256(cdf).hexdigest()
        np.savez(tmp_path/'final'/filename, ids=ids, cdf=cdf, names=names, source=digest(path))
        a, b, p = cdf.astype(float)
        direct = np.stack([a, b, .5*(a+b), .73*a+.27*b, p])
        errors = direct - (y[..., None] <= audit.GRID[:-1])
        markers.append((errors**2 @ np.diff(np.log1p(audit.GRID))).mean(1).T)
        shuffles.append(permuted_scores(cdf[-1], y, random))
        medians.append(median_error(cdf, y))
        above.append((y > audit.GRID[-1]).sum(0))
    markers, shuffles, medians = map(np.array, (markers, shuffles, medians))
    scores = markers.mean(1)
    saved = dict(methods=methods, marker_scores=markers, scores=scores, shuffle_scores=shuffles,
                 median_errors=medians, grid_overflow=np.array(above),
                 primary=expected(scores, methods, 65536, True),
                 unweighted=expected(scores[:, [0, 1, 2, 4]], audit.columns(names), 65536),
                 single=expected(scores[:, [0, 1, 4]], names, 65536),
                 conventional=expected(scores[:, [0, 4]], ['a', 'population'], 65536),
                 median_singles=expected(medians, names, 65536, True),
                 assignment=expected(np.c_[shuffles.mean(1), scores[:, -1]], ['random', 'population'], 65536),
                 by_marker={t: expected(markers[:, j], methods, 8192) for j, t in enumerate(audit.TARGETS)})
    saved['assignment']['permutation_p'] = (1+(shuffles.mean(0) <= scores[:, -1].mean()).sum())/1001
    (tmp_path/'Newcastle_bank.json').write_text(json.dumps(bank))
    checked = audit.site_replay(tmp_path, 'Newcastle', bank, saved, methods, extra)
    assert max(checked['max_absolute_deltas'].values()) < 1e-12
    assert checked['grid_overflow_by_marker'] == [3, 0, 0, 0, 0, 0, 0]
    saved['scores'][0, 3] -= .01
    with pytest.raises(AssertionError):
        audit.site_replay(tmp_path, 'Newcastle', bank, saved, methods, extra)
