"""Synthetic family 214 and 218 projections, outcomes and replay receipts."""
import gzip
import json

import numpy as np
import pytest

from scripts import repeat_reduced_budget as budget
from scripts import repeat_reduced_packets as packets
from scripts.repeat_panel_holdout import digest
from test_repeat_reduced_packets import files, issue, seal, study


CONTROLS = ('reliability', 'fixed16', 'marker16', 'sparsity16', 'anchored', 'limited')
SHARED = ('marginal', 'ridge_cdf_100', 'forest_shared_2', 'kumo', 'tabdpt', 'cytovi', 'direct')


def test_paired_contrasts_and_reference_cost():
    full = {k: [2., 4., 8.] for k in (*SHARED, 'pooled')}
    short = {k: [3., 6., 4.] for k in (*SHARED, *CONTROLS)}
    short['adaptive16'] = [2., 3., 4.]
    contrasts = budget.paired(full, short, draws=256)
    weights = np.random.default_rng(218).multinomial(3, [1/3]*3, size=256)
    assert set(contrasts) == {*CONTROLS, 'pooled', 'same_method'}
    assert set(contrasts['same_method']) == set(SHARED)
    for label in (*CONTROLS, 'pooled', *SHARED):
        equal = label in CONTROLS
        rival = short[label] if equal else full[label]
        candidate = short[label] if label in SHARED else short['adaptive16']
        stats = contrasts['same_method'][label] if label in SHARED else contrasts[label]
        assert stats['seed'] == 218 and stats['equal_input'] == equal
        assert stats['percent'] == pytest.approx(100 * (1 - sum(candidate) / sum(rival)))
        gains = 100 * (1 - (weights @ candidate) / (weights @ rival))
        np.testing.assert_allclose(stats['percent_uncertainty']['interval97_5'],
                                   np.quantile(gains, [.0125, .9875]), atol=1e-12)
        if not equal:
            assert stats['cost_percent'] == -stats['percent']
            for level, bounds in stats['percent_uncertainty'].items():
                assert stats['cost_percent_uncertainty'][level] == [-bounds[1], -bounds[0]]
    full['direct'] = [0., 0., 0.]
    zero = budget.paired(full, short, draws=32)['same_method']['direct']
    assert zero['gain'] == pytest.approx(-13/3)
    assert zero['cost_percent'] is zero['cost_percent_uncertainty'] is None


def synthetic_scores(folder, protocol, path):
    methods = [*SHARED, 'pooled'] if protocol == 214 else [*SHARED, *CONTROLS, 'adaptive16']
    auth = json.loads((folder/'authorized.json').read_text())
    header = dict(protocol=protocol, nominee=methods[-1], primary_sites=list(packets.SITES),
                  secondary_sites=[], claim_eligible_by_size=True)
    if protocol == 218:
        header.update(secondary_to=214, reference_cells=16)
    report = dict(**header, markers=list(budget.TARGETS), grid=budget.GRID.tolist(),
                  authorization=auth, sites={})
    for site, count in packets.COUNTS.items():
        donors = json.loads((folder/(site+'.json')).read_text())['donors']
        names = [*reversed(methods[:-1]), 'a+b', methods[-1]]
        report['sites'][site] = dict(donors=sorted(donors), pools=[donors[k]['pool'] for k in sorted(donors)],
                                     methods=names, scores=[list(range(1, len(names)+1))]*count)
    path.write_bytes(gzip.compress(json.dumps(report).encode()))
    sha = digest(path)
    sites = {s: dict(score_sha256=sha, bank_sha256=h) for s,h in auth['banks'].items()}
    (folder/'replay.json').write_text(json.dumps(dict(**header, score_sha256=sha, sites=sites)))
    return report


@pytest.fixture
def reports(study):
    parent, root = study
    for folder in (parent, root):
        names = ['weights/stable.pt', 'weights/spectrum.pt']
        (folder/'weights').mkdir()
        for name in names:
            (folder/name).write_text(name)
        if folder == root:
            names.extend(['parent_inputs.json', 'parent_inputs.sha256'])
        seal(folder, 'design', names)
    packets.extract(parent, root)
    issue(root)
    (parent/'outcomes').mkdir()
    for source in (root/'parent_targets').glob('*.npz'):
        (parent/'outcomes'/source.name).write_bytes(source.read_bytes())
    auth = dict(utc='parent', verified=[{}], banks={})
    for site in packets.SITES:
        p = parent/(site+'_bank.json')
        p.write_text(site)
        auth['banks'][site] = digest(p)
    (parent/'authorized.json').write_text(json.dumps(auth))
    path = parent/'scored/results/repeat_pooled_scores.json.gz'
    path.parent.mkdir(parents=True)
    synthetic_scores(parent, 214, path)
    seal(parent, 'scored', [*files(parent,'outcomes'), str(path.relative_to(parent)),
                            'authorized.json', 'replay.json'])
    for key in ('scored.json', 'scored.sha256', 'replay.json', 'authorized.json'):
        (root/'parent_targets'/key).write_bytes((parent/key).read_bytes())
    seal(root, 'parent_targets', [str(p.relative_to(root)) for p in (root/'parent_targets').iterdir()])
    auth = json.loads((root/'authorized.json').read_text())
    auth['verified'][-1] = json.loads((root/'parent_targets.json').read_text())
    (root/'authorized.json').write_text(json.dumps(auth))
    packets.extract(parent, root, outcomes=True)
    short = root/'short.json.gz'
    synthetic_scores(root, 218, short)
    return parent, root, path, short


def test_integration_and_cross_release_provenance(reports):
    parent, root, path, short = reports
    comparison = budget.evaluate(*reports)
    assert comparison['score_sha256'] == {'214': digest(path), '218': digest(short)}
    for site, count in packets.COUNTS.items():
        row = comparison['sites'][site]
        assert row['pooled']['donors'] == count
        assert row['pooled']['rival_loss'] == 9
        assert row['pooled']['loss'] == 15
        assert row['reliability']['rival_loss'] == 6
        assert row['same_method']['direct']['rival_loss'] == 1
        assert row['same_method']['direct']['loss'] == 7
    for folder in (parent, root):
        target = next((folder/'outcomes').glob('*.npz'))
        saved = target.read_bytes()
        with np.load(target) as old:
            fields = dict(old)
        for key in ('ids', 'y'):
            changed = fields[key][::-1] if key == 'ids' else fields[key]+1
            np.savez(target, **{**fields, key: changed})
            with pytest.raises(ValueError):
                budget.evaluate(*reports)
        target.write_bytes(saved)
    for target in (short, path, parent/'replay.json', root/'weights/stable.pt', parent/'weights/spectrum.pt',
                   root/'parent_targets/scored.json', root/'Miami_bank.json'):
        saved = target.read_bytes()
        target.write_bytes(saved+b' ')
        with pytest.raises(ValueError):
            budget.evaluate(*reports)
        target.write_bytes(saved)
    replay = root/'replay.json'
    receipt = json.loads(replay.read_bytes())
    receipt['score_sha256'] = '0'*64
    replay.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        budget.evaluate(*reports)


def test_reject_different_participants_markers_or_methods(reports):
    _, root, _, short = reports
    rosters = packets.rosters(root, packets.stage(root, 'inputs'))
    report = json.loads(gzip.decompress(short.read_bytes()))
    for key in ('markers', 'grid', 'protocol', 'reference_cells', 'secondary_to', 'nominee',
                'pools', 'donors', 'scores', 'methods'):
        row = report if key in report else report['sites']['Miami']
        saved = row[key]
        if key in ('markers', 'grid', 'pools', 'donors'):
            row[key] = saved[::-1]
        elif key == 'scores':
            row[key] = saved[:-1]
        elif key == 'methods':
            row[key] = [saved[1], *saved[1:]]
        else:
            row[key] = 'incorrect'
        with pytest.raises(ValueError):
            budget.columns(report, 218, rosters)
        row[key] = saved
