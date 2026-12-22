"""Synthetic archives only. Check both reference sizes, all rival scores and registered decisions."""
import gzip
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import repeat_external_replay as audit
from scripts import repeat_external_score as score
from scripts.repeat_surface_confirmation_replay import marker_losses, shuffled_scores
from scripts.repeat_surface_score import envelope, permuted_scores


NAMES = audit.PREFIX + ['other', 'candidate']


@pytest.mark.parametrize('budget,n', [('short', 16), ('full', 128)])
def test_held_cells_and_standalone_identity(tmp_path, budget, n):
    for folder in ('calibration', 'final', 'standalone', 'outcomes'):
        (tmp_path / budget / folder).mkdir(parents=True)
    for folder in ('full', 'short'):
        (tmp_path / folder / 'outcomes').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    ids = np.arange(768)
    target = rng.integers(30, size=(768, 6))
    target[-1, 0] = 3000
    source = tmp_path / budget / 'calibration/k.npz'
    np.savez(source, ids=ids, reference_ids=np.arange(768, 768+n), x=np.ones((n, 7), int),
             query=np.ones((768, 7), int), y=target[:n])
    cdf = np.sort(rng.random((3, 768, 6, 64), dtype=np.float32), axis=-1)
    cdf[0] = target[..., None] <= audit.GRID[:-1]
    bank = dict(methods=['a', 'b', 'candidate'], entries={'k': sha256(cdf).hexdigest()},
                cli={'k': sha256(cdf[-1]).hexdigest()})
    digest = sha256(source.read_bytes()).hexdigest()
    np.savez(tmp_path / budget / 'final/k.npz', ids=ids, cdf=cdf, names=bank['methods'], source=digest)
    standalone = tmp_path / budget / 'standalone/k.npz'
    values = dict(ids=ids, source=digest, cdf=cdf[-1], grid=audit.GRID, inputs=audit.INPUTS, markers=audit.TARGETS)
    np.savez(standalone, **values)
    for folder in ('full', 'short'):
        np.savez(tmp_path / folder / 'outcomes/k.npz', ids=ids, y=target)

    def read():
        return audit.donor(tmp_path, budget, 'k', bank, np.random.default_rng(55))

    marker, medians, shuffles, above = read()
    np.testing.assert_array_equal(marker[:, 0], np.zeros(6))
    np.testing.assert_array_equal(above, [1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(shuffles, permuted_scores(cdf[-1], target, np.random.default_rng(55)))
    assert medians[0] > 0
    for wrong in [dict(source='changed'), dict(ids=ids[::-1]), dict(cdf=cdf[1]),
                  dict(inputs=audit.INPUTS[::-1]), dict(grid=audit.GRID[:-1])]:
        np.savez(standalone, **{**values, **wrong})
        with pytest.raises(ValueError):
            read()
    np.savez(standalone, **values)
    other = 'full' if budget == 'short' else 'short'
    np.savez(tmp_path / other / 'outcomes/k.npz', ids=ids, y=target + 1)
    with pytest.raises(ValueError):
        read()


@pytest.mark.parametrize('budget,protocol', [('full', 219), ('short', 220)])
def test_all_reselected_and_fixed_comparisons(budget, protocol):
    methods, _ = audit.field(NAMES)
    assert len(methods) == 2381 and methods[-2:] == ['75:cytovi+other', 'candidate']
    rng = np.random.default_rng(protocol)
    n = 15
    values = rng.uniform(.25, .75, (n, 6, len(NAMES)))
    values[..., -1] = .1
    a, b = np.triu_indices(40, 1)
    blends = [w * values[..., a] + (1-w) * values[..., b] for w in (.5, .25, .75)]
    marker = np.concatenate([values[..., :-1], *blends, values[..., -1:]], axis=2)**2
    base = marker[..., [*range(820), -1]]
    scores = marker.mean(1)
    errors, shuffled, above = rng.random((n, 41)), rng.uniform(.1, .9, (n, 1000)), np.zeros((n, 6), int)
    shuffled[:, :2] = scores[:, [-1]] + np.array([.5e-12, 1.5e-12])

    def expected(loss, names, detailed=False, draws=32):
        return envelope(loss, names, -1, draws, protocol, detailed, alpha=.05/(protocol*(protocol+1)), two_sites=True)

    labels, positions = audit.conventional(NAMES, methods)
    saved = dict(methods=methods, pools=['z', 'a', 'z']*5, marker_scores=marker, scores=scores,
                 median_errors=errors, shuffle_scores=shuffled, grid_overflow=above,
                 primary=expected(scores, methods, True), unweighted=expected(base.mean(1), methods[:820]+['candidate']),
                 single=expected((values**2).mean(1), NAMES), median_singles=expected(errors, NAMES, True),
                 conventional=expected(scores[:, positions], labels), replication_eligible=True, serial_passes=True,
                 assignment=expected(np.c_[shuffled.mean(1), scores[:, -1]], ['random', 'candidate']),
                 by_marker={t: expected(marker[:, k], methods, draws=16) for k, t in enumerate(audit.TARGETS)})
    saved['batch'] = expected(np.stack([scores[np.asarray(saved['pools']) == k].mean(0) for k in ('a', 'z')]), methods)
    saved['batch'].update(batches=['a', 'z'], sizes=[5, 10], unit='batch', caution='very few batches')
    saved['assignment']['permutation_p'] = 2/1001
    rows = list(zip(base, errors, shuffled, above))
    checked = audit.compare(saved, NAMES, rows, budget, draws=32, marker_draws=16)
    assert checked['primary']['competitors'] == 2380
    assert checked['conventional']['competitors'] == 780
    assert checked['assignment']['permutation_p'] == 2/1001
    assert checked['replication_eligible'] is True and checked['serial_passes'] is True
    json.dumps(checked, allow_nan=False)
    # Sub-tolerance edits to a tied permutation must not change its decision.
    adjusted = shuffled.copy()
    adjusted[:, 0] += .75e-12
    changed = dict(saved, shuffle_scores=adjusted, assignment=dict(saved['assignment'], permutation_p=1/1001))
    with pytest.raises(ValueError, match='assignment probability'):
        audit.compare(changed, NAMES, rows, budget, draws=32, marker_draws=16)
    saved['primary']['every_fixed_rival'][methods[-2]]['interval97_5'][0] += .01
    with pytest.raises(AssertionError):
        audit.verify(scores, methods, saved['primary'], 32, protocol, detailed=True)


def test_zero_reference_and_failed_criteria():
    loss = np.array([[0., .2], [0., .4], [0., .3]])
    with np.errstate(divide='ignore'):
        saved = envelope(loss, ['perfect', 'candidate'], 1, 23, 219, alpha=.05/(219*220), two_sites=True)
    saved['percent'] = None
    checked = audit.verify(loss, ['perfect', 'candidate'], saved, 23, 219)
    assert checked['percent'] is checked['percent_uncertainty'] is None
    good = dict(interval97_5=[.1, .5], serial_bootstrap_lower=.01, permutation_p=.025)
    assert audit.decisions(good, good, 15, 2) == (True, True)
    for n, b, change in [(14, 2, {}), (15, 1, {}), (15, 2, dict(permutation_p=.026)),
                         (15, 2, dict(interval97_5=[0., .1]))]:
        assert audit.decisions(good, {**good, **change}, n, b) == (False, True)
    assert audit.decisions(checked, good, 15, 2) == (False, False)


def test_scored_bank_with_duplicate_forecasts(tmp_path):
    rng = np.random.default_rng(42)
    queries = {}
    for i in range(4):
        y = rng.integers(30, size=(16, 6))
        cdf = np.sort(rng.random((len(NAMES), 16, 6, 64), dtype=np.float32), axis=-1)
        cdf[1] = cdf[0]
        queries[tmp_path / f'x{i}.npz'] = cdf, y
    saved = score.measure(list(queries), ['B', 'A', 'B', 'B'], NAMES, queries.__getitem__,
                          budget='full', draws=32, marker_draws=16)
    rng = np.random.default_rng(20261215219)
    rows = []
    for cdf, y in queries.values():
        median = audit.GRID[(cdf < .5).sum(-1)]
        error = np.abs(np.log1p(median)-np.log1p(y)).mean((1, 2))
        rows.append((marker_losses(cdf, y, audit.GRID), error, shuffled_scores(cdf[-1], y, audit.GRID, rng),
                     (y > audit.GRID[-1]).sum(0)))
    checked = audit.compare(saved, NAMES, rows, 'full', draws=32, marker_draws=16)
    assert max(checked['max_absolute_deltas'].values()) < 2e-11
    saved['scores'][0][0] += .01
    with pytest.raises(ValueError, match='participant losses'):
        audit.compare(saved, NAMES, rows, 'full', draws=32, marker_draws=16)


def test_joint_header_and_attrition_tampering(tmp_path, monkeypatch):
    folder = tmp_path / 'short'
    folder.mkdir()
    records, hashes, sites = {}, {}, {}
    for site in ('CAVA', 'Immuno'):
        donors = {f'{site}-{i:02}': dict(pool=str(i%2), batch=str(i%2)) for i in range(15)}
        records[site] = donors
        bank = dict(methods=NAMES, nominee=NAMES[-1], entries=dict.fromkeys(donors, '0'*64))
        payload = json.dumps(bank).encode()
        (folder / f'{site}_bank.json').write_bytes(payload)
        hashes[site] = sha256(payload).hexdigest()
        sites[site] = dict(donors=sorted(donors), pools=[v['pool'] for v in donors.values()])
    auth = dict(utc='then', banks=dict(short=hashes, full=hashes))
    issued = dict(stage='issued', release='registered')
    (tmp_path / 'issued.json').write_text(json.dumps(issued))
    (tmp_path / 'authorized.json').write_text(json.dumps(auth))
    for k in ('full', 'short'):
        (tmp_path / k / 'outcomes').mkdir(parents=True)
        for group in records.values():
            for key in group:
                (tmp_path / k / 'outcomes' / (key + '.npz')).touch()
    report = dict(protocol=220, budget='short', nominee=NAMES[-1], grid=audit.GRID.tolist(),
                  markers=list(audit.TARGETS), primary_sites=list(records), secondary_sites=[], sites=sites,
                  reference_cells=16, secondary_to=219, claim_eligible_by_size=True, issued=issued, authorization=auth)
    monkeypatch.setattr(audit, 'authorize', lambda sources, root: records)
    assert list(audit.banks(tmp_path, tmp_path, report, 'short', NAMES)) == list(records)
    monkeypatch.setitem(sys.modules, 'scripts.repeat_external_issue', SimpleNamespace(METHODS={'short': NAMES}))
    monkeypatch.setattr(audit, 'compare', lambda saved, *args: dict(
        replication_eligible=saved['donors'][0].startswith('CAVA'), serial_passes=True))
    path = tmp_path / 'scores.json.gz'
    for claimed, serial in [(False, True), (True, True), (False, False)]:
        path.write_bytes(gzip.compress(json.dumps(dict(report, replication_eligible=claimed,
                                                        serial_passes=serial)).encode()))
        if claimed or not serial:
            with pytest.raises(ValueError, match='joint decision'):
                audit.run(tmp_path, tmp_path, 'short', path)
        else:
            assert audit.run(tmp_path, tmp_path, 'short', path)['score_sha256'] == sha256(path.read_bytes()).hexdigest()
    for wrong in [dict(protocol=219), dict(budget='full'), dict(secondary_to=213),
                  dict(authorization={}), dict(reference_cells=128), dict(markers=list(audit.TARGETS)[::-1])]:
        with pytest.raises(ValueError):
            audit.banks(tmp_path, tmp_path, {**report, **wrong}, 'short', NAMES)
    sites['CAVA']['donors'].reverse()
    with pytest.raises(ValueError):
        audit.banks(tmp_path, tmp_path, report, 'short', NAMES)
