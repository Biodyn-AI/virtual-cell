"""Synthetic lanes with identical local barcodes and disjoint selected target rows."""
import hashlib
import json

import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from scripts import repeat_panel_holdout as reader
from scripts import repeat_panel_eligibility as eligibility
from scripts.repeat_surface_data import BACKBONE, TARGETS


def fake_site(root, site, monkeypatch, poison=False):
    files, codes, metadata, calls = {}, [], [], []
    path = root/'reserved'/site
    path.mkdir(parents=True)
    sample = 'T0' if site == 'NIH' else 'P-A'
    for lane in (1,2):
        files['B1',lane] = f'{lane}.h5'
        for cell in range(500):
            code = f'id-{cell}'
            if site == 'NIH':
                calls.append((('P',sample,'B1',lane,code),False))
                codes.append(f'B1/{lane}/{code}')
            else:
                codes.append(f'L{lane}_{code}')
                metadata.append((f'L{lane}','P',sample,1,codes[-1]))
    order = sorted(range(1000),key=lambda j:hashlib.sha256(
        f'surface-v1/{site}/P/{sample}/1/{codes[j]}'.encode()).digest())
    counts = np.arange(27000).reshape(1000,27)+1
    raw = counts.astype(float)
    if poison:
        raw[order[128:],20:] = np.nan
    for i,filename in enumerate(files.values()):
        rows = slice(500*i,500*(i+1))
        with h5py.File(path/filename,'w') as stream:
            if site == 'NIH':
                group = stream.create_group('matrix')
                for alias in ('name','id'):
                    group['features/'+alias] = np.asarray((BACKBONE+TARGETS)[::-1],dtype='S')
                group['features/feature_type'] = np.asarray(['Antibody Capture']*27,dtype='S')
                group['barcodes'] = np.asarray([s.split('/')[-1] for s in codes[rows]],dtype='S')
            else:
                group = stream.create_group('unknown')
                group['barcodes'] = np.asarray(codes[rows],dtype='S')
                group['gene_names'] = np.asarray(eligibility.HDF5[::-1],dtype='S')
            block = csc_matrix(raw[rows,::-1].T)
            for key in ('shape','indices','indptr','data'):
                group[key] = getattr(block,key)
    monkeypatch.setattr(eligibility,'panels',lambda root,site,expected:
                        sorted((root/'reserved'/site).glob('*.h5'),reverse=True))
    if site == 'NIH':
        monkeypatch.setattr(eligibility,'read_metadata',lambda p: (
            {('B1','P','HTO1'):sample},files,list(range(26,-1,-1))))
        monkeypatch.setattr(eligibility,'linked',lambda p: calls)
    else:
        monkeypatch.setattr(eligibility,'identifier_rows',lambda p: metadata)
    return counts[order[:896]],np.asarray(codes)[order[:896]]


@pytest.mark.parametrize('site',['Xvir','NIH'])
def test_query_poison_never_reaches_calibration(tmp_path,site,monkeypatch):
    expect,ids = fake_site(tmp_path,site,monkeypatch,poison=True)
    root = tmp_path/'output'
    reader.run(tmp_path,root,site)
    stem = site+'-'+hashlib.sha256(f'{site}/P'.encode()).hexdigest()[:16]
    with np.load(root/'calibration'/(stem+'.npz')) as cal:
        assert set(cal.files) == {'x','y','query','ids','reference_ids'}
        np.testing.assert_equal(cal['ids'],ids[128:])
        np.testing.assert_equal(cal['reference_ids'],ids[:128])
        np.testing.assert_equal(cal['x'],expect[:128,:20])
        np.testing.assert_equal(cal['y'],expect[:128,20:])
        np.testing.assert_equal(cal['query'],expect[128:,:20])
    assert not (root/'outcomes').exists()
    with pytest.raises(FileNotFoundError):
        reader.run(tmp_path,root,site,outcomes=True)


def test_both_banks_and_calibration_required(tmp_path,monkeypatch):
    root = tmp_path/'output'
    banks,truth,stems = {},{},{}
    for site in ('NIH','Xvir'):
        truth[site] = fake_site(tmp_path,site,monkeypatch)
        reader.run(tmp_path,root,site)
        meta = json.loads((root/(site+'.json')).read_text())
        stems[site], = meta['donors']
        record = meta['donors'][stems[site]]
        assert record['count'] == record['eligible'] == 1000 and record['pool'] == '1'
        bank = root/(site+'_bank.json')
        bank.write_text(json.dumps({'entries': {stems[site]:'c'*64}}))
        banks[site] = hashlib.sha256(bank.read_bytes()).hexdigest()
    authorization = root/'authorized.json'
    authorization.write_text(json.dumps({'banks':dict(banks,NIH='0'*64)}))
    with pytest.raises(ValueError):
        reader.run(tmp_path,root,'Xvir',outcomes=True)
    assert not (root/'outcomes').exists()
    authorization.write_text(json.dumps({'banks':banks}))
    for site in ('Xvir','NIH'):
        reader.run(tmp_path,root,site,outcomes=True)
        with np.load(root/'outcomes'/(stems[site]+'.npz')) as outcome:
            assert set(outcome.files)=={'ids','y'}
            np.testing.assert_equal(outcome['ids'],truth[site][1][128:])
            np.testing.assert_equal(outcome['y'],truth[site][0][128:,20:])
    (root/'calibration'/(stems['Xvir']+'.npz')).write_bytes(b'changed')
    with pytest.raises(ValueError):
        reader.run(tmp_path,root,'NIH',outcomes=True)
