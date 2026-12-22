"""Paired budget checks on simulated archives, without any evaluation packets."""
import gzip
import json

import numpy as np
import pytest

from scripts import repeat_external_cost as study


def test_shared_names_exclude_two_different_estimators():
    common = study.common()
    assert len(common) == len(set(common)) == 65
    assert set(study.EXCLUDED) == {'fixed', 'shape'}
    assert common[:39] == study.replay.PREFIX
    assert common[-2:] == ['balanced', 'matched']
    assert not set(common) & set(study.EXCLUDED)


def test_cost_is_ratio_of_paired_means_not_mean_of_individual_ratios():
    full, short = np.array([1., 2., 4.]), np.array([.5, 2., 6.])
    weights = np.random.default_rng(220).multinomial(3, [1/3]*3, 512) / 3
    row = study.cost(full, short, weights)
    assert row['cost_percent'] == pytest.approx(100 * 1.5 / 7)
    assert row['donor_costs'] == [-.5, 0., 2.]
    assert (row['wins_16'], row['ties'], row['wins_128']) == (1, 1, 1)
    draws = 100 * (weights @ short / (weights @ full) - 1)
    for level, alpha in [('95', .025), ('97_5', .0125), ('99_375', .003125)]:
        np.testing.assert_allclose(row['cost_percent_uncertainty']['interval' + level],
                                   np.quantile(draws, [alpha, 1-alpha]))
    zero = study.cost(np.zeros(3), short, weights)
    assert zero['cost_percent'] is None and zero['cost_percent_uncertainty'] is None
    assert zero['cost'] == pytest.approx(short.mean())
    mixed = study.cost(np.array([0., 1., 2.]), short, weights)
    assert mixed['cost_percent'] is not None and mixed['cost_percent_uncertainty'] is None


def release(root, name, files):
    manifest = root / (name + '.sha256')
    manifest.write_text(''.join(f'{study.digest(root / k)}  {k}\n' for k in files))
    receipt = dict(stage=name, release=study.digest(manifest))
    (root / (name + '.json')).write_text(json.dumps(receipt))
    return receipt


@pytest.fixture
def archive(tmp_path, monkeypatch):
    methods = {b: study.replay.PREFIX + ['shape', 'fixed', b, 'balanced', 'matched']
               for b in study.replay.PROTOCOL}
    monkeypatch.setattr(study, 'METHODS', methods)
    keys, signed, outcomes = {}, ['attrition.json'], ['authorized.json']
    attrition, banks = {}, {'full': {}, 'short': {}}
    for site in study.replay.SITES:
        cohort = {str(i): (str(i%2), 900) for i in range(15)}
        attrition[site] = study.packets.attrition(site, cohort)
        for budget, n in study.packets.BUDGETS.items():
            folder = tmp_path / budget
            for name in ('calibration', 'outcomes'):
                (folder / name).mkdir(parents=True, exist_ok=True)
            donors = {}
            for person, (group, count) in cohort.items():
                key = study.packets.token(site, person)
                path = folder / 'calibration' / (key + '.npz')
                ids = np.arange(128, 896).astype(str)
                np.savez(path, ids=ids, reference_ids=np.arange(n).astype(str),
                         x=np.ones((n, 7), 'i4'), y=np.ones((n, 6), 'i4'), query=np.ones((768, 7), 'i4'))
                np.savez(folder / 'outcomes' / path.name, ids=ids, y=np.ones((768, 6), 'i4'))
                donors[key] = study.packets.donor(path, person, group, count)
                signed.append(f'{budget}/calibration/{path.name}')
                outcomes.append(f'{budget}/outcomes/{path.name}')
            keys[site] = sorted(donors)
            roster = dict(site=site, donors=donors, **attrition[site])
            (folder / f'{site}.json').write_text(json.dumps(roster))
            entry = dict.fromkeys(donors, 'e' * 64)
            bank = dict(methods=methods[budget], entries=entry, cli=entry, nominee='matched')
            path = folder / f'{site}_bank.json'
            path.write_text(json.dumps(bank))
            signed.extend([f'{budget}/{site}.json', f'{budget}/{site}_bank.json'])
            banks[budget][site] = study.digest(path)
    (tmp_path / 'attrition.json').write_text(json.dumps(attrition))
    issued = release(tmp_path, 'issued', signed)
    auth = dict(verified=[issued], banks=banks, utc='released')
    (tmp_path / 'authorized.json').write_text(json.dumps(auth))
    release(tmp_path, 'targets', outcomes)
    for budget, protocol in study.replay.PROTOCOL.items():
        names = methods[budget]
        labels, _ = study.replay.field(names)
        header = dict(protocol=protocol, budget=budget, reference_cells=study.packets.BUDGETS[budget],
                      primary_sites=list(keys), secondary_sites=[], nominee='matched', claim_eligible_by_size=True,
                      serial_passes=False, replication_eligible=False)
        if budget == 'short':
            header['secondary_to'] = 219
        report = dict(**header, issued=issued, authorization=auth, sites={},
                      markers=list(study.replay.TARGETS), grid=study.replay.GRID.tolist())
        audit = dict(**header, sites={})
        for site in keys:
            donor = json.loads((tmp_path / budget / (site + '.json')).read_bytes())['donors']
            scores = np.full((15, len(labels)), 3.)
            scores[:, labels.index('kumo+cytovi')] = 2.
            scores[:, labels.index('balanced')] = 1.5
            scores[:, labels.index(budget)] = 1.
            scores[:, -1] = 1.25 if budget == 'full' else 1.5
            stats = dict(serial_passes=False, replication_eligible=False)
            for endpoint, rival in [('primary', budget), ('conventional', 'kumo+cytovi')]:
                values = scores[:, labels.index(rival)]
                gain = float(values.mean() - scores[:, -1].mean())
                stats[endpoint] = dict(winner=rival, loss=scores[:, -1].mean(), rival_loss=values.mean(),
                                       seed=protocol, draws=65536, gain=gain, percent=100*gain/values.mean(),
                                       competitors=len(labels)-1 if endpoint == 'primary' else 780,
                                       interval95=[gain, gain], interval97_5=[gain, gain],
                                       interval99_375=[gain, gain], percent_uncertainty=None,
                                       donor_gains_vs_point_rival=(values-scores[:, -1]).tolist())
            report['sites'][site] = dict(donors=keys[site], pools=[donor[k]['pool'] for k in keys[site]],
                                         methods=labels, scores=scores.tolist(),
                                         marker_scores=np.repeat(scores[:, None], 6, 1).tolist(), **stats)
            audit['sites'][site] = dict(bank_sha256=banks[budget][site], **stats)
        path = tmp_path / budget / 'scores.json.gz'
        path.write_bytes(gzip.compress(json.dumps(report).encode()))
        audit['score_sha256'] = study.digest(path)
        for site in keys:
            audit['sites'][site]['score_sha256'] = audit['score_sha256']
        (tmp_path / budget / 'replay.json').write_text(json.dumps(audit))
    return tmp_path


def test_aligned_comparisons_and_wins(archive):
    report = study.run(archive, draws=64)
    assert report['supplementary'] and report['seed'] == 220
    for row in report['sites'].values():
        assert row['costs']['matched']['cost_percent'] == pytest.approx(20.)
        assert row['costs']['matched']['wins_128'] == 15
        assert all(m['cost_percent'] == pytest.approx(20.) for m in row['by_marker'].values())
        assert row['within']['full']['balanced']['wins'] == 15
        assert row['within']['short']['balanced']['ties'] == 15
        assert row['within']['short']['conventional']['wins'] == 15
        assert row['within']['full']['primary']['losses'] == 15
        assert row['within']['full']['primary']['original_reselected']['seed'] == 219
        assert row['within']['short']['conventional']['original_reselected']['competitors'] == 780
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('bad', ['score', 'bank', 'targets', 'first16', 'roster', 'interval', 'decision'])
def test_digest_and_identity_mismatches_rejected(archive, bad):
    folder = archive / 'short'
    if bad == 'score':
        path = folder / 'scores.json.gz'
        path.write_bytes(path.read_bytes() + b'x')
    elif bad in ('bank', 'interval', 'decision'):
        path = folder / 'replay.json'
        audit = json.loads(path.read_bytes())
        if bad == 'bank':
            audit['sites']['CAVA']['bank_sha256'] = 'f' * 64
        elif bad == 'interval':
            audit['sites']['CAVA']['primary']['interval97_5'][0] += .2
        else:
            audit['replication_eligible'] = True
        path.write_text(json.dumps(audit))
    elif bad == 'roster':
        path = folder / 'scores.json.gz'
        report = json.loads(gzip.decompress(path.read_bytes()))
        report['sites']['CAVA']['donors'].reverse()
        path.write_bytes(gzip.compress(json.dumps(report).encode()))
        audit = json.loads((folder / 'replay.json').read_bytes())
        audit['score_sha256'] = study.digest(path)
        for row in audit['sites'].values():
            row['score_sha256'] = audit['score_sha256']
        (folder / 'replay.json').write_text(json.dumps(audit))
    else:
        path = next((folder / ('outcomes' if bad == 'targets' else 'calibration')).glob('*.npz'))
        with np.load(path) as old:
            arrays = dict(old)
        arrays['y'][0, 0] += 1
        np.savez(path, **arrays)
        if bad == 'targets':
            release(archive, 'targets', list(study.packets.stage(archive, 'targets')))
    with pytest.raises(ValueError):
        study.run(archive, draws=32)
