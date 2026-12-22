"""Synthetic family 212 banks and paired score checks only."""
from hashlib import sha256
from itertools import combinations, islice
import json

import numpy as np
import pytest

from scripts import repeat_acquisition_replay as audit
from scripts.repeat_acquisition_score import analyze
from scripts.repeat_surface_score import envelope


def release(root, trial=14, size=17):
    for folder in ('calibration', 'final', 'outcomes'):
        (root/folder).mkdir()
    sites, hashes, manifest = {}, {}, []
    for site in ('Chongqing', 'HCC'):
        donors = {}
        for i in range(size):
            key = f'{site}-{i:02}'
            for folder in ('calibration', 'final', 'outcomes'):
                (root/folder/(key+'.npz')).write_bytes(b'placeholder')
            donors[key] = dict(pool=str(i), trial=site=='HCC' and i>=size-trial,
                               calibration_sha256=sha256(b'placeholder').hexdigest())
        raw = json.dumps(dict(nominee='antibody', methods=['population', 'antibody'],
                              entries=dict.fromkeys(donors, 'stub'))).encode()
        (root/f'{site}_bank.json').write_bytes(raw)
        hashes[site] = sha256(raw).hexdigest()
        manifest.append(f'{hashes[site]}  {site}_bank.json\n')
        (root/f'{site}.json').write_text(json.dumps(dict(site=site, donors=donors)))
        for label in ([site] if site=='Chongqing' else ['HCC', 'HCC_all']):
            keys = [k for k in donors if label!='HCC' or donors[k]['trial']]
            sites[label] = dict(donors=keys, pools=[donors[k]['pool'] for k in keys])
    receipt = ''.join(manifest).encode()
    (root/'issued.sha256').write_bytes(receipt)
    auth, issued = dict(banks=hashes), dict(release=sha256(receipt).hexdigest())
    (root/'authorized.json').write_text(json.dumps(auth))
    (root/'issued.json').write_text(json.dumps(issued))
    return dict(protocol=212, nominee='antibody', markers=list(audit.TARGETS), grid=audit.GRID.tolist(),
                coefficients_sha256=audit.WEIGHT_HASH, authorization=auth, issued=issued, sites=sites,
                primary_sites=['Chongqing', 'HCC'], secondary_sites=['HCC_all'],
                claim_eligible_by_size=trial>=15)


@pytest.mark.parametrize('trial', [2, 14, 15, 17])
def test_trial_and_sensitivity_share_one_bank(tmp_path, trial):
    report = release(tmp_path, trial)
    banks = audit.banks(tmp_path, report)
    assert banks['HCC'] is banks['HCC_all']
    report['claim_eligible_by_size'] = trial < 15
    with pytest.raises(ValueError):
        audit.banks(tmp_path, report)


@pytest.mark.parametrize('trial,size', [(1, 17), (14, 14)])
def test_size_floors(tmp_path, trial, size):
    with pytest.raises(ValueError):
        audit.banks(tmp_path, release(tmp_path, trial, size))


@pytest.mark.parametrize('defect', ['swapped', 'string', 'unset', 'pool', 'missing', 'changed',
                                    'unauthorized', 'bank', 'issued'])
def test_invalid_release(tmp_path, defect):
    report = release(tmp_path)
    path = tmp_path/'HCC.json'
    roster = json.loads(path.read_bytes())
    if defect == 'swapped':
        report['sites']['HCC'] = report['sites']['HCC_all']
    elif defect == 'string':
        roster['donors']['HCC-00']['trial'] = 'false'
    elif defect == 'unset':
        del roster['donors']['HCC-00']['trial']
    elif defect == 'pool':
        roster['donors']['HCC-00']['pool'] = '1'
    elif defect == 'missing':
        (tmp_path/'outcomes'/'HCC-00.npz').unlink()
    elif defect == 'changed':
        (tmp_path/'calibration'/'HCC-00.npz').write_bytes(b'changed')
    elif defect == 'bank':
        (tmp_path/'HCC_bank.json').write_bytes(b'{}')
    elif defect == 'issued':
        (tmp_path/'issued.sha256').write_bytes(b'')
    else:
        report['authorization']['banks']['HCC'] = 'forged'
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError):
        audit.banks(tmp_path, report)


def test_legacy_and_new_rivals_but_no_nominee_pairs():
    names = [f'm{i}' for i in range(106)] + audit.POPULATION + ['new', 'antibody']
    methods, extra = audit.field(names, {'m0+m1': .25})
    assert methods[-3:] == ['population+new', 'uk:m0+m1', 'antibody']
    assert sum('antibody' in name for name in methods) == 1
    scores = np.zeros(len(methods)-1)
    scores[1], scores[methods.index('m0+m1')] = 1., .25
    assert audit.expand(scores, extra)[-2] == .25**2
    for bad in [names[:-1], names[:-2]+['population', 'antibody'], names[:119]+names[120:]]:
        with pytest.raises(ValueError):
            audit.field(bad, {'m0+m1': .25})
    for bad in [{'m0+m1': 1.5}, {'m0+antibody': .5}, {'m0+population': .5}]:
        with pytest.raises(ValueError):
            audit.field(names, bad)


def test_resampling_and_fixed_intervals():
    names = ['left', 'right', 'antibody']
    loss = np.array([[.4, .1, .2], [.1, .6, .3], [.2, .15, .12]])
    saved = envelope(loss, names, 2, 431, 212, True, alpha=.05/(212*213), two_sites=True)
    assert audit.verify(loss, names, saved, 431, detailed=True)['winner']=='left'
    with pytest.raises(ValueError):
        audit.verify(loss, names, dict(saved, seed=211), 431, detailed=True)
    saved['every_fixed_rival']['right']['interval97_5'][0] += .01
    with pytest.raises(AssertionError):
        audit.verify(loss, names, saved, 431, detailed=True)


def test_all_thirteen_comparisons_against_scorer():
    names = [f'm{i}' for i in range(106)] + audit.POPULATION + ['antibody']
    names[38] = 'cytovi'
    weights = {'+'.join(p):.35 for p in islice(combinations(names[:97], 2), 4655)}
    methods, extra = audit.field(names, weights)
    rng = np.random.default_rng(42)
    # One synthetic CDF value per marker suffices for exact quadratic losses.
    singles = rng.uniform(.1, .9, (3, 7, len(names)))
    left, right = np.triu_indices(len(names)-1, 1)
    midpoints = (singles[..., left]+singles[..., right])/2
    base = np.concatenate((singles[..., :-1], midpoints, singles[..., -1:]), axis=2)**2
    historical = np.array([names.index(k) for pair in weights for k in pair.split('+')]).reshape(-1, 2)
    weighted = .65*singles[..., historical[:, 0]]+.35*singles[..., historical[:, 1]]
    full = np.concatenate((base[..., :-1], weighted**2, base[..., -1:]), axis=2)
    medians, shuffles = rng.random((3, len(names))), rng.random((3, 1000))
    above = np.zeros((3, 7), dtype=int)
    saved = analyze(names, methods, full, medians, shuffles, 32, 16)
    saved['grid_overflow'] = above.tolist()
    checked = audit.compare(saved, names, methods, extra, zip(base, medians, shuffles, above), 32, 16)
    assert checked['primary']['competitors'] == 11915
    assert checked['conventional']['competitors'] == 780
    assert len(checked['by_marker']) == 7
    assert max(checked['max_absolute_deltas'].values()) < 1e-14
