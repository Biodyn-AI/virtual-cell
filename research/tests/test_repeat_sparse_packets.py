"""Generate both sparse formats locally. No study records are used."""
import gzip
from hashlib import sha256
import json

import h5py
import numpy as np
import pytest

from scripts import repeat_sparse_packets as reader


POSITIONS = [3,0,1,2,4,5,6,12,11,10,9,8,7]


def sample(folder,key,n):
    """Two duplicate IDs, one zero-visible cell and an unreadable unrelated feature."""
    ids = ['duplicate','duplicate']+[f'bc{i}-1' for i in range(2,n)]
    values = np.column_stack((np.arange(n)+1,np.arange(n)+10,np.full(n,-1)))
    values[4,0] = 0
    values[:2,0] = -1
    if folder.name=='Berlin':
        values[2:4,0] = -1  # V1 PBMC mask must be applied before projection
        urls = {'h5':key+'.h5'}
        with h5py.File(folder/urls['h5'],'w') as stream:
            matrix = stream.create_group('matrix')
            matrix['shape'] = [14,n]
            matrix['barcodes'] = np.asarray(ids,dtype='S')
            matrix['indptr'] = np.arange(n+1,dtype=np.int64)*3
            matrix['indices'] = np.tile([3,12,13],n)
            matrix['data'] = values.ravel()
    else:
        urls = {k:key+'-'+k+'.gz' for k in ('features','barcodes','matrix')}
        (folder/urls['features']).write_bytes(gzip.compress(b'synthetic'))
        (folder/urls['barcodes']).write_bytes(gzip.compress(('\n'.join(ids)+'\n').encode()))
        with gzip.open(folder/urls['matrix'],'wt') as stream:
            stream.write(f'%%MatrixMarket matrix coordinate integer general\n14 {n} {3*n}\n')
            for j,(visible,target,other) in enumerate(values,1):
                stream.write(f'4 {j} {visible}\n13 {j} {target}\n14 {j} {other}\n')
    return {k:'https://example.org/'+v for k,v in urls.items()},set(ids)-{'bc2-1','bc3-1'}


def cohort(tmp_path,monkeypatch):
    root = tmp_path/'root'
    root.mkdir()
    listing,masks = {},{}
    for site in ('Berlin','Stanford'):
        folder = tmp_path/site
        folder.mkdir()
        entries = [(f'{site}{i:02}',str(i),1,902) for i in range(15)]
        if site=='Stanford':
            entries += [('aborted','0',0,898),('later','0',2,950),('tied','0',1,950),
                        ('shortA','other',0,500),('shortB','other',1,500)]
        for key,person,rank,n in entries:
            urls,mask = sample(folder,key,n)
            listing[key] = dict(site=site,person=person,rank=rank,batch=str(rank),visit=str(rank),urls=urls)
            if site=='Berlin':
                masks[key] = mask
    monkeypatch.setattr(reader,'inventory',lambda sources:listing)
    monkeypatch.setattr(reader,'berlin_ids',lambda sources:masks)
    monkeypatch.setattr(reader,'markers',lambda path,site:(14,POSITIONS))
    hashes = {str(p.relative_to(tmp_path)):reader.digest(p) for site in reader.SITES
              for p in (tmp_path/site).iterdir()}
    (tmp_path/'matrix.json').write_text(json.dumps(hashes))
    (root/'matrix.sha256').write_text(reader.digest(tmp_path/'matrix.json')+'  matrix.json\n')
    (root/'design.sha256').write_text(reader.digest(root/'matrix.sha256')+'  matrix.sha256\n')
    receipt = json.dumps(dict(stage='design',release=reader.digest(root/'design.sha256')))
    for name in ('design.json','design_verified.json'):
        (root/name).write_text(receipt)
    return root


def authorize(root):
    banks = {}
    for site in reader.SITES:
        donors = json.loads((root/(site+'.json')).read_text())['donors']
        entries = {k:'a'*64 for k in donors}
        path = root/(site+'_bank.json')
        path.write_text(json.dumps(dict(nominee='sparse',cli=entries,entries=entries)))
        banks[site] = reader.digest(path)
    (root/'authorized.json').write_text(json.dumps(dict(banks=banks,verified=True,utc='synthetic')))


def test_two_sites_reselect_without_pooling_and_release_disjoint_queries(tmp_path,monkeypatch):
    root = cohort(tmp_path,monkeypatch)
    project = reader.project
    reads = []
    def trace(paths,shape,features,cells):
        if list(features)==POSITIONS[7:]:
            reads.append(len(cells))
        return project(paths,shape,features,cells)
    monkeypatch.setattr(reader,'project',trace)
    for site in reader.SITES:
        reader.extract(tmp_path,root,site)
    assert reads==[128]*30
    authorize(root)
    for site in reader.SITES:
        reader.extract(tmp_path,root,site,True)
        roster = json.loads((root/(site+'.json')).read_text())
        assert roster['initial']==(16 if site=='Stanford' else 15)
        assert roster['eligible']==len(roster['donors'])==15
        token = site+'-'+sha256(f'{site}/0'.encode()).hexdigest()[:16]
        entry = roster['donors'][token]
        assert entry['count']==902 and entry['repeated_positions']==2
        assert entry['source_key']==site+'00' and entry['pool']==entry['batch']=='1'
        candidates = [i for i in range(2 if site=='Stanford' else 4,902) if i!=4]
        assert entry['eligible']==len(candidates)
        prefix = f'surface-v1/{site}/0/{site}00/'
        chosen = sorted(candidates,key=lambda i:sha256(f'{prefix}bc{i}-1'.encode()).digest())[:896]
        with np.load(root/'calibration'/(token+'.npz')) as cal, np.load(root/'outcomes'/(token+'.npz')) as out:
            assert set(cal.files)=={'x','reference_ids','query','ids','y'} and set(out.files)=={'ids','y'}
            assert cal['x'].shape==(128,7) and cal['query'].shape==(768,7)
            assert cal['y'].shape==(128,6) and out['y'].shape==(768,6)
            np.testing.assert_array_equal(cal['ids'],out['ids'])
            np.testing.assert_array_equal(np.r_[cal['reference_ids'],out['ids']],[f'bc{i}-1' for i in chosen])
            np.testing.assert_array_equal(np.r_[cal['x'][:,0],cal['query'][:,0]],np.array(chosen)+1)
            np.testing.assert_array_equal(np.r_[cal['y'][:,0],out['y'][:,0]],np.array(chosen)+10)
    assert reads==[128]*30+[768]*30
    with pytest.raises(ValueError):
        reader.extract(tmp_path,root,'Berlin')
    (root/'Stanford_bank.json').write_text('{}')
    with pytest.raises(ValueError):
        reader.extract(tmp_path,root,'Berlin',True)
    assert reads==[128]*30+[768]*30


def test_seals_and_malformed_sources_fail_closed(tmp_path,monkeypatch):
    with pytest.raises(FileNotFoundError):
        reader.extract(tmp_path,tmp_path,'Stanford')
    root = cohort(tmp_path,monkeypatch)
    with pytest.raises(FileNotFoundError):
        reader.extract(tmp_path,root,'Berlin',True)
    (tmp_path/'Berlin'/'Berlin00.h5').write_bytes(b'unregistered')
    with pytest.raises(ValueError,match='source'):
        reader.extract(tmp_path,root,'Berlin')
    (tmp_path/'matrix.json').write_text('{}')
    with pytest.raises(ValueError,match='manifest'):
        reader.extract(tmp_path,root,'Stanford')
    assert not list((root/'calibration').glob('*.npz'))


def test_csc_projection_rejects_forbidden_values_only_if_selected(tmp_path):
    folder = tmp_path/'Berlin'
    folder.mkdir()
    sample(folder,'toy',16)
    paths = {'h5':folder/'toy.h5'}
    actual = reader.project(paths,(14,16),[12,3],[7,4])
    np.testing.assert_array_equal(actual,[[17,8],[14,0]])
    for features,cells in [([3],[2]),([13],[6])]:
        with pytest.raises(ValueError):
            reader.project(paths,(14,16),features,cells)
    with pytest.raises(ValueError):
        reader.project(paths,(14,17),[3],[5])


def test_unsigned_csc_pointers(tmp_path):
    folder = tmp_path/'Berlin'
    folder.mkdir()
    sample(folder,'unsigned',16)
    path = folder/'unsigned.h5'
    with h5py.File(path,'a') as source:
        group = source['matrix']
        indptr = group['indptr'][:]
        del group['indptr']
        group['indptr'] = indptr.astype(np.uint64)
    actual = reader.project({'h5':path},(14,16),[12,3],[7,4])
    np.testing.assert_array_equal(actual,[[17,8],[14,0]])


def test_no_query_reads_if_roster_or_calibration_changed(tmp_path,monkeypatch):
    root = cohort(tmp_path,monkeypatch)
    for site in reader.SITES:
        reader.extract(tmp_path,root,site)
    authorize(root)
    project = reader.project
    def visible_only(paths,shape,features,cells):
        assert list(features)==POSITIONS[:7]
        return project(paths,shape,features,cells)
    monkeypatch.setattr(reader,'project',visible_only)
    path = root/'Berlin.json'
    original = path.read_bytes()
    roster = json.loads(original)
    token = next(iter(roster['donors']))
    roster['donors'][token]['source_key'] = 'another-visit'
    path.write_text(json.dumps(roster))
    with pytest.raises(ValueError,match='selection'):
        reader.extract(tmp_path,root,'Berlin',True)
    path.write_bytes(original)
    (root/'calibration'/(token+'.npz')).write_bytes(b'changed')
    with pytest.raises(ValueError,match='Calibration'):
        reader.extract(tmp_path,root,'Stanford',True)
    assert not (root/'outcomes').exists()


def test_insufficient_participants_never_trigger_target_projection(tmp_path,monkeypatch):
    root = cohort(tmp_path,monkeypatch)
    masks = reader.berlin_ids(tmp_path)
    masks['Berlin00'] = {'bc10-1'}
    monkeypatch.setattr(reader,'berlin_ids',lambda sources:masks)
    project = reader.project
    def visible_only(paths,shape,features,cells):
        assert list(features)==POSITIONS[:7]
        return project(paths,shape,features,cells)
    monkeypatch.setattr(reader,'project',visible_only)
    with pytest.raises(ValueError,match='Insufficient'):
        reader.extract(tmp_path,root,'Berlin')
    assert not (root/'calibration').exists()
