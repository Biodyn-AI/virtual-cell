"""Synthetic family 213 archives for the 16-reference secondary protocol."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import repeat_short_packets as packets


def seal(folder,stage,names):
    manifest = folder/f'{stage}.sha256'
    manifest.write_text(''.join(f'{packets.digest(folder/name)}  {name}\n' for name in names))
    receipt = json.dumps(dict(stage=stage,release=packets.digest(manifest)))
    (folder/f'{stage}.json').write_text(receipt)
    if stage=='design':
        (folder/'design_verified.json').write_text(receipt)


def files(folder,group):
    return [group+'/'+p.name for p in sorted((folder/group).glob('*.npz'))]


def inputs(folder):
    return files(folder,'calibration')+[s+'.json' for s in packets.SITES]


@pytest.fixture
def study(tmp_path):
    parent,root = tmp_path/'parent',tmp_path/'short'
    root.mkdir()
    (root/'rule').write_text('Synthetic')
    (parent/'calibration').mkdir(parents=True)
    (parent/'outcomes').mkdir()
    ids = np.array([f'cell-{i}' for i in range(896)])
    for site in packets.SITES:
        donors = {}
        for i in range(15):
            token,batch = f'{site}-{i:016x}',str(i%2)
            cal = parent/'calibration'/(token+'.npz')
            x = np.arange(896*7,dtype='i4').reshape(896,7)+i
            y = np.arange(896*6,dtype='i4').reshape(896,6)+2*i
            np.savez_compressed(cal,x=x[:128],y=y[:128],query=x[128:],reference_ids=ids[:128],ids=ids[128:])
            np.savez_compressed(parent/'outcomes'/cal.name,y=y[128:],ids=ids[128:])
            donors[token] = dict(source_key='K'+str(i),batch=batch,pool=batch,count=896,
                                 repeated_positions=0,eligible=896,calibration_sha256=packets.digest(cal))
        (parent/f'{site}.json').write_text(json.dumps(dict(site=site,initial=19,eligible=15,donors=donors)))
    seal(parent,'inputs',inputs(parent))
    seal(parent,'scored',files(parent,'outcomes'))
    for suffix in ('json','sha256'):
        (root/f'parent_inputs.{suffix}').write_bytes((parent/f'inputs.{suffix}').read_bytes())
    seal(root,'design',['rule','parent_inputs.json','parent_inputs.sha256'])
    return parent,root


def issue(root,bad=None):
    seal(root,'inputs',inputs(root))
    seal(root,'advance',['inputs.json'])
    seal(root,'timing',['advance.json'])
    bank_hashes = {}
    for folder in ('final','standalone'):
        (root/folder).mkdir(exist_ok=True)
        for path in (root/'calibration').glob('*.npz'):
            (root/folder/path.name).write_bytes(b'signed prediction')
    for site in packets.SITES:
        names = [*packets.CONVENTIONAL,*[f'rival-{i}' for i in range(32)],
                 'limited','starting_short','stack','shape','reliability']
        donors = json.loads((root/f'{site}.json').read_text())['donors']
        bank = dict(methods=names,nominee='reliability',entries={k:'a'*64 for k in donors},
                    cli={k:'b'*64 for k in donors})
        if site=='Berlin':
            if bad=='cli':
                bank['cli'].pop(next(iter(donors)))
            if bad=='different':
                names[50] = 'other'
            if bad=='order':
                names[-2] = 'other'
            if bad=='nominee':
                bank['nominee'] = 'sparse'
        path = root/f'{site}_bank.json'
        path.write_text(json.dumps(bank))
        bank_hashes[site] = packets.digest(path)
    signed = inputs(root)+files(root,'final')+files(root,'standalone')+[s+'_bank.json' for s in packets.SITES]
    signed += ['inputs.json','inputs.sha256','advance.json','advance.sha256','timing.json','timing.sha256']
    seal(root,'issued',signed[1:] if bad=='missing' else signed)
    verified = [json.loads((root/(name+'.json')).read_bytes())
                for name in ('parent_inputs','design','inputs','advance','timing','issued','../parent/scored')]
    if bad=='unbound':
        verified[2]['release'] = 'f'*64
    if bad=='other_scored':
        verified[-1]['release'] = 'f'*64
    auth = dict(verified=verified,utc='test',banks=bank_hashes)
    (root/'authorized.json').write_text(json.dumps(auth))


def guard_parent(monkeypatch,parent):
    op = Path.open
    def guard(path,*args,**kwargs):
        if path.is_relative_to(parent/'outcomes') or path in (parent/'scored.sha256',parent/'scored.json'):
            pytest.fail('Read parent query outcomes before authorization and complete preflight')
        return op(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guard)


def test_both_sites_exact_subset_and_authorized_release(study,monkeypatch):
    parent,root = study
    with monkeypatch.context() as patch:
        guard_parent(patch,parent)
        packets.extract(parent,root)
        packets.extract(parent,root)
        assert packets.audit(parent,root)=={s:dict(participants=15,visible_values=15*784*7,
                                           reference_values=15*16*6) for s in packets.SITES}
        assert not (root/'outcomes').exists()
    issue(root)
    packets.extract(parent,root,outcomes=True)
    report = packets.audit(parent,root,outcomes=True)
    assert report['Berlin']['query_values']==15*768*6 and report['Stanford']['query_cells']==15*768
    for target in (root/'calibration').glob('*.npz'):
        with np.load(target) as now, np.load(parent/'calibration'/target.name) as old:
            assert set(now.files)==set(old.files)
            for key in old.files:
                expected = old[key][:16] if key in ('x','y','reference_ids') else old[key]
                np.testing.assert_array_equal(now[key],expected,strict=True)
        with np.load(root/'outcomes'/target.name) as query, np.load(parent/'outcomes'/target.name) as old:
            for key in ('ids','y'):
                np.testing.assert_array_equal(query[key],old[key],strict=True)
    with pytest.raises(ValueError):
        packets.extract(parent,root)
    target = next((root/'outcomes').glob('*.npz'))
    with np.load(target) as query:
        changed = dict(ids=query['ids'],y=query['y']+1)
    np.savez(target,**changed)
    with pytest.raises(ValueError):
        packets.audit(parent,root,outcomes=True)


@pytest.mark.parametrize('bad',['cli','different','order','nominee','missing','inputs','final','not_verified','unbound'])
def test_release_is_joint_and_signed(study,bad,monkeypatch):
    parent,root = study
    packets.extract(parent,root)
    issue(root,bad)
    if bad=='inputs':
        (root/'inputs.sha256').write_text('')
    if bad=='final':
        next((root/'final').glob('Berlin-*.npz')).write_bytes(b'changed')
    if bad=='not_verified':
        path = root/'authorized.json'
        path.write_text(json.dumps(dict(json.loads(path.read_text()),verified=[])))
    guard_parent(monkeypatch,parent)
    with pytest.raises(ValueError):
        packets.extract(parent,root,outcomes=True)
    assert not (root/'outcomes').exists()


def test_resealed_wrong_reference_fails_before_outcomes(study,monkeypatch):
    parent,root = study
    packets.extract(parent,root)
    target = next((root/'calibration').glob('Berlin-*.npz'))
    with np.load(target) as packet:
        changed = dict(packet)
    changed['x'][0] += 1
    np.savez(target,**changed)
    path = root/'Berlin.json'
    roster = json.loads(path.read_bytes())
    roster['donors'][target.stem]['calibration_sha256'] = packets.digest(target)
    path.write_text(json.dumps(roster))
    issue(root)
    guard_parent(monkeypatch,parent)
    with pytest.raises(ValueError):
        packets.audit(parent,root)
    with pytest.raises(ValueError):
        packets.extract(parent,root,outcomes=True)


@pytest.mark.parametrize('bad',['design','unsigned','source','wrong_query','changed_outcomes','other_scored','parent_swap'])
def test_changed_or_unsigned_parent(study,bad):
    parent,root = study
    outcome = bad in ('wrong_query','changed_outcomes','other_scored')
    if outcome:
        packets.extract(parent,root)
        issue(root,bad)
    if bad in ('wrong_query','changed_outcomes'):
        path = next((parent/'outcomes').glob('Berlin-*.npz'))
        with np.load(path) as old:
            changed = dict(ids=old['ids'][::-1],y=old['y'])
        np.savez(path,**changed)
        if bad=='wrong_query':
            seal(parent,'scored',files(parent,'outcomes'))
            issue(root)
    elif bad=='parent_swap':
        seal(parent,'inputs',list(reversed(inputs(parent))))
    elif bad=='design':
        (root/'rule').write_text('changed')
    elif bad=='unsigned':
        seal(parent,'inputs',inputs(parent)[1:])
    elif bad=='source':
        next((parent/'calibration').glob('*.npz')).write_bytes(b'changed')
    with pytest.raises(ValueError):
        packets.extract(parent,root,outcomes=outcome)
    assert not (root/('outcomes' if outcome else 'calibration')).exists()
