"""Synthetic packets only. Recompute examples directly from simple probability mixtures."""
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_sparse_replay as audit
from scripts.repeat_surface_score import envelope, permuted_scores


NAMES = audit.PREFIX + ['other', 'sparse']


def release(root):
    sites, hashes, manifest = {}, {}, []
    for folder in ('calibration', 'final', 'outcomes'):
        (root/folder).mkdir()
    for site in ('Stanford', 'Berlin'):
        donors = {}
        for i in range(15):
            token = f'{site}-{i:016x}'
            for folder in ('calibration', 'final', 'outcomes'):
                (root/folder/(token+'.npz')).write_bytes(b'test')
            donors[token] = dict(source_key=str(i), pool=str(i%3), batch=str(i%3),
                                 calibration_sha256=sha256(b'test').hexdigest())
        (root/f'{site}.json').write_text(json.dumps(dict(site=site, initial=18, eligible=15, donors=donors)))
        bank = dict(methods=NAMES, nominee='sparse', entries=dict.fromkeys(donors, '0'*64),
                    cli=dict.fromkeys(donors, '1'*64))
        raw = json.dumps(bank).encode()
        (root/f'{site}_bank.json').write_bytes(raw)
        hashes[site] = sha256(raw).hexdigest()
        manifest.append(f'{hashes[site]}  {site}_bank.json\n')
        sites[site] = dict(donors=sorted(donors), pools=[v['pool'] for v in donors.values()])
    receipt = ''.join(manifest).encode()
    (root/'issued.sha256').write_bytes(receipt)
    auth = dict(banks=hashes, verified=True, utc='test')
    issued = dict(stage='issued', release=sha256(receipt).hexdigest())
    (root/'authorized.json').write_text(json.dumps(auth))
    (root/'issued.json').write_text(json.dumps(issued))
    return dict(protocol=213, nominee='sparse', markers=list(audit.TARGETS), grid=audit.GRID.tolist(),
                authorization=auth, issued=issued, sites=sites, primary_sites=list(sites),
                secondary_sites=[], claim_eligible_by_size=True)


@pytest.mark.parametrize('bad', ['source', 'roster', 'batch', 'activation', 'missing', 'issue',
                                 'bank', 'placeholder', 'initial', 'stage'])
def test_authorized_two_site_release(tmp_path, bad):
    report = release(tmp_path)
    assert set(audit.banks(tmp_path, report)) == {'Stanford', 'Berlin'}
    path = tmp_path/'Stanford.json'
    roster = json.loads(path.read_bytes())
    key = min(roster['donors'])
    if bad == 'source':
        roster['donors'][key]['source_key'] = '1'
    elif bad == 'placeholder':
        roster['donors'][key]['source_key'] = 'None'
    elif bad == 'initial':
        roster['initial'] = 14
    elif bad == 'stage':
        report['issued']['stage'] = 'design'
        (tmp_path/'issued.json').write_text(json.dumps(report['issued']))
    elif bad == 'roster':
        report['sites']['Stanford']['donors'].reverse()
    elif bad == 'batch':
        roster['donors'][key]['batch'] = '1'
    elif bad == 'activation':
        report['authorization']['verified'] = False
    elif bad == 'missing':
        (tmp_path/'outcomes'/(key+'.npz')).unlink()
    elif bad == 'issue':
        (tmp_path/'issued.sha256').write_bytes(b'changed')
    else:
        (tmp_path/'Berlin_bank.json').write_bytes(b'{}')
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError):
        audit.banks(tmp_path, report)


def test_sealed_six_marker_packet(tmp_path):
    for folder in ('calibration', 'final', 'outcomes'):
        (tmp_path/folder).mkdir()
    rng = np.random.default_rng(42)
    ids = np.arange(768).astype(str)
    y = rng.integers(30, size=(768, 6))
    y[-1, 0] = 3000
    source = tmp_path/'calibration/k.npz'
    np.savez(source, ids=ids, reference_ids=np.arange(768,896).astype(str),
             x=np.ones((128,7), int), query=np.ones((768,7), int), y=y[:128])
    cdf = np.sort(rng.random((3,768,6,64), dtype=np.float32), axis=-1)
    cdf[0] = y[...,None] <= audit.GRID[:-1]
    bank = dict(methods=['a','b','sparse'], entries={'k':sha256(cdf).hexdigest()},
                cli={'k':sha256(cdf[-1]).hexdigest()})
    np.savez(tmp_path/'final/k.npz', ids=ids, cdf=cdf, names=bank['methods'],
             source=sha256(source.read_bytes()).hexdigest())
    np.savez(tmp_path/'outcomes/k.npz', ids=ids, y=y)
    def read():
        return audit.donor(tmp_path, 'k', bank, np.random.default_rng(20261214213))
    marker, _, shuffles, above = read()
    np.testing.assert_array_equal(marker[:,0], np.zeros(6))
    np.testing.assert_array_equal(above, [1,0,0,0,0,0])
    midpoint = cdf[:2].mean(0, dtype=float)
    residual = midpoint - (y[...,None] <= audit.GRID[:-1])
    np.testing.assert_allclose(marker[:,2], (residual**2 @ np.diff(np.log1p(audit.GRID))).mean(0))
    np.testing.assert_allclose(shuffles, permuted_scores(cdf[-1], y, np.random.default_rng(20261214213)))
    np.savez(tmp_path/'outcomes/k.npz', ids=ids[::-1], y=y)
    with pytest.raises(ValueError, match='outcome'):
        read()
    bank['cli']['k'] = '0'*64
    with pytest.raises(ValueError, match='CDF'):
        read()


def test_perfect_rival_has_no_relative_gain():
    loss = np.array([[0., .2], [0., .4], [0., .3]])
    names = ['perfect', 'sparse']
    with np.errstate(divide='ignore'):
        saved = envelope(loss, names, 1, 23, 213, alpha=.05/(213*214), two_sites=True)
    saved['percent'] = None
    stats = audit.verify(loss, names, saved, 23)
    assert stats['percent'] is stats['percent_uncertainty'] is None


def test_all_endpoints_and_pair_directions():
    for bad in (NAMES[1:], NAMES[:-1]+['other'], NAMES[:-2]+['x+y','sparse'],
                audit.PREFIX+['sparse'], audit.PREFIX+['uk:old','sparse']):
        with pytest.raises(ValueError):
            audit.field(bad)
    methods, extra = audit.field(NAMES)
    assert methods[-2] == '75:cytovi+other'
    assert sum('sparse' in name for name in methods) == 1
    rng = np.random.default_rng(43)
    f = rng.uniform(.1,.9,(3,6,len(NAMES)))
    i,j = np.triu_indices(40,1)
    mixtures = [w*f[...,i]+(1-w)*f[...,j] for w in (.5,.25,.75)]
    marker = np.concatenate([f[...,:-1], *mixtures, f[...,-1:]], axis=2)**2
    base = marker[..., [*range(820), -1]]
    scores = marker.mean(1)
    errors, shuffled, above = rng.random((3,41)), rng.random((3,1000)), np.zeros((3,6),int)
    # One permutation is a numerical tie. The other lies outside the tolerance.
    shuffled[:,:2] = scores[:,[-1]] + np.array([.5e-12, 1.5e-12])
    def expected(loss, names, detailed=False, draws=32):
        return envelope(loss, names, -1, draws, 213, detailed, alpha=.05/(213*214), two_sites=True)
    labels, positions = audit.conventional(NAMES, methods)
    saved = dict(methods=methods, pools=['z','a','z'], marker_scores=marker, scores=scores,
                 median_errors=errors, shuffle_scores=shuffled, grid_overflow=above,
                 primary=expected(scores, methods, True),
                 unweighted=expected(base.mean(1), methods[:820]+['sparse']),
                 single=expected((f**2).mean(1), NAMES), median_singles=expected(errors, NAMES, True),
                 conventional=expected(scores[:,positions], labels),
                 batch=expected(np.array([scores[1], scores[[0,2]].mean(0)]), methods),
                 assignment=expected(np.c_[shuffled.mean(1), scores[:,-1]], ['random','sparse']),
                 by_marker={t:expected(marker[:,k], methods, draws=16) for k,t in enumerate(audit.TARGETS)})
    saved['assignment']['permutation_p'] = (2+(shuffled[:,2:].mean(0)<=scores[:,-1].mean()).sum())/1001
    saved['batch'].update(batches=['a','z'], sizes=[1,2], unit='batch', caution='very few batches')
    rows = list(zip(base, errors, shuffled, above))
    checked = audit.compare(saved, NAMES, methods, extra, rows, 32, 16)
    assert checked['primary']['competitors'] == 2380
    assert checked['conventional']['competitors'] == 780
    assert checked['batch']['donors'] == 2
    saved['batch']['batches'].reverse()
    with pytest.raises(ValueError):
        audit.compare(saved, NAMES, methods, extra, rows, 32, 16)
    saved['primary']['every_fixed_rival'][methods[-2]]['interval97_5'][0] += .01
    with pytest.raises(AssertionError):
        audit.verify(scores, methods, saved['primary'], 32, detailed=True)
