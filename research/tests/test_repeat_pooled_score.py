"""Synthetic verification of the Miami and Melbourne protocol and 213 defaults."""
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_sparse_replay as audit
from scripts import repeat_sparse_score as score
from scripts.repeat_surface_score import median_error


NAMES = audit.PREFIX + ['sparse'] + [f'extra_{i}' for i in range(31)] + ['pooled']


def test_method_registration_and_defaults():
    original = audit.PREFIX + ['other', 'sparse']
    score.check_names(original)
    assert audit.field(original)[0][-1] == 'sparse'
    assert score.report({s:dict(donors=[]) for s in ('Stanford','Berlin')}, {}, {})['protocol'] == 213
    for names in [NAMES, NAMES[:42]+['pooled']]:
        score.check_names(names, protocol=214)
        assert audit.field(names, protocol=214)[0][-1] == 'pooled'
        with pytest.raises(ValueError):
            score.check_names(names)
    for bad in (NAMES[:41]+['pooled'], NAMES[:39]+NAMES[40:], NAMES[:-1]+['new'],
                NAMES[:-2]+['sparse','pooled'], NAMES[:-2]+['25:alias','pooled']):
        for validate in (score.check_names, audit.field):
            with pytest.raises(ValueError):
                validate(bad, protocol=214)
    for validate in (score.check_names, audit.field):
        with pytest.raises(ValueError):
            validate(NAMES, protocol=215)


def test_pooled_scores_and_independent_replay(tmp_path):
    rng = np.random.default_rng(42)
    files = [tmp_path / f'mock{i}.npz' for i in range(4)]
    forecasts = {f:(np.sort(rng.random((72,10,6,64), dtype=np.float32), axis=-1),
                    rng.integers(30, size=(10,6))) for f in files}
    study = score.measure(files, ['B','A','A','A'], NAMES, forecasts.__getitem__,
                          draws=64, marker_draws=32, protocol=214)
    methods, extra = audit.field(NAMES, protocol=214)
    assert study['methods'] == methods
    assert methods.count('pooled') == 1 and sum('pooled' in k for k in methods) == 1
    assert '75:sparse+extra_1' in methods
    assert study['primary']['competitors'] == 7526
    assert study['conventional']['competitors'] == 780
    assert study['single']['competitors'] == 71
    assert study['batch']['sizes'] == [3,1]
    assert study['batch']['donors'] == 2
    generator = np.random.default_rng(20261214214)
    rows = []
    for cdf,y in forecasts.values():
        base = audit.marker_losses(cdf, y, audit.GRID)
        rows.append((base, median_error(cdf,y), audit.shuffled_scores(cdf[-1],y,audit.GRID,generator),
                     (y > audit.GRID[-1]).sum(0)))
    assert score.extend(NAMES, base, protocol=214)[0] == methods
    checked = audit.compare(study, NAMES, methods, extra, rows, 64, 32, protocol=214)
    assert max(checked['max_absolute_deltas'].values()) < 1e-12
    report = score.report({'Miami':study,'Melbourne':study}, {}, {}, protocol=214)
    assert report['nominee'] == 'pooled' and report['protocol'] == 214
    assert report['primary_sites'] == ['Miami','Melbourne'] and not report['claim_eligible_by_size']
    table = list(score.summary(report))
    assert len(table) == 26 and {row['nominee'] for row in table} == {'pooled'}
    assert all(row['alpha'] == .05/(214*215) for row in table)
    assert all(study[key]['seed'] == 214 for key in ('primary','batch','single','assignment'))
    with pytest.raises(ValueError):
        audit.verify(np.asarray(study['scores']), methods, study['primary'], 64)


def test_unique_participants_can_share_a_batch(tmp_path):
    path = tmp_path / 'Melbourne.json'
    donors = {f'p{i}':dict(source_key=f's{i}', batch=str(i%2), pool=str(i%2)) for i in range(15)}
    roster = dict(site='Melbourne', initial=16, eligible=15, donors=donors)
    path.write_text(json.dumps(roster))
    paths, pools = score.participants(tmp_path, 'Melbourne', donors)
    assert len(paths) == 15 and len(set(pools)) == 2
    donors['p1']['source_key'] = 's0'
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError):
        score.participants(tmp_path, 'Melbourne', donors)


def test_joint_approval_is_specific_to_the_two_new_sites(tmp_path):
    # Preflight checks the inventory and release receipts without opening outcomes.
    for folder in ('calibration','final','outcomes'):
        (tmp_path/folder).mkdir()
    sites, hashes = {}, {}
    for site in ('Miami','Melbourne'):
        donors = {}
        for i in range(15):
            token = f'{site}-{i:016x}'
            for folder in ('calibration','final','outcomes'):
                (tmp_path/folder/(token+'.npz')).touch()
            donors[token] = dict(source_key=f'mock/{token}', pool=str(i%2), batch=str(i%2),
                                 calibration_sha256=sha256(b'').hexdigest())
        roster = dict(site=site, initial=16, eligible=15, donors=donors)
        (tmp_path/f'{site}.json').write_text(json.dumps(roster))
        bank = dict(methods=NAMES, nominee='pooled', entries=dict.fromkeys(donors,'0'*64),
                    cli=dict.fromkeys(donors,'1'*64))
        raw = json.dumps(bank).encode()
        (tmp_path/f'{site}_bank.json').write_bytes(raw)
        hashes[site] = sha256(raw).hexdigest()
        sites[site] = dict(donors=sorted(donors), pools=[d['pool'] for d in donors.values()])
    manifest = ''.join(f'{v}  {k}_bank.json\n' for k,v in hashes.items()).encode()
    (tmp_path/'issued.sha256').write_bytes(manifest)
    issued = dict(stage='issued', release=sha256(manifest).hexdigest())
    auth = dict(verified=True, utc='synthetic', banks=hashes)
    (tmp_path/'issued.json').write_text(json.dumps(issued))
    (tmp_path/'authorized.json').write_text(json.dumps(auth))
    report = score.report(sites, issued, auth, protocol=214)
    assert score.preflight(tmp_path, protocol=214)[2] == audit.banks(tmp_path, report, protocol=214)
    with pytest.raises(ValueError):
        score.preflight(tmp_path)
    with pytest.raises(ValueError):
        audit.banks(tmp_path, report)
    (tmp_path/'authorized.json').write_text(json.dumps(dict(auth, verified=False)))
    with pytest.raises(ValueError):
        score.preflight(tmp_path, protocol=214)
    with pytest.raises(ValueError):
        audit.banks(tmp_path, report, protocol=214)
