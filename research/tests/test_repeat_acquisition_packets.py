import gzip
import json

import numpy as np
import pytest

from scripts import repeat_acquisition_packets as reader


def fixture(tmp_path,monkeypatch):
    folder = tmp_path/'HCC'
    folder.mkdir()
    manifest = {}
    files = {'matrix':'counts.gz','barcodes':'ids.gz','features':'features.gz'}
    for key,name in files.items():
        with gzip.open(folder/name,'wt') as out:
            if key=='barcodes':
                out.write(''.join(f'id{j}\n' for j in range(900)))
        manifest[key] = dict(name=name,sha256=reader.digest(folder/name))
    monkeypatch.setattr(reader,'markers',lambda path,site:(27,list(range(27))))
    return dict(site='HCC',person='B-01',urls=files),manifest


def test_disjoint_reference_and_query_reads(tmp_path,monkeypatch):
    sample,manifest = fixture(tmp_path,monkeypatch)
    selections = []
    def project(path,shape,features,cells):
        if len(features)==20:
            x = np.ones((900,20),dtype=np.int32)
            x[-3:] = 0
            return x
        selections.append(set(cells))
        return np.tile(np.array(cells,dtype=np.int32)[:,None],(1,7))
    monkeypatch.setattr(reader,'project',project)
    key,desc,cal = reader.packet(tmp_path,tmp_path,'GSM123',sample,manifest,False)
    assert len(selections)==1 and len(selections[0])==128
    assert desc['eligible']==897 and desc['trial'] and desc['pool']=='GSM123'
    assert set(cal['reference_ids']).isdisjoint(cal['ids'])
    assert 'id899' not in set(cal['ids'])|set(cal['reference_ids'])
    (tmp_path/'calibration').mkdir()
    reader.save(tmp_path/'calibration'/(key+'.npz'),cal)
    again,second,observed = reader.packet(tmp_path,tmp_path,'GSM123',sample,manifest,True)
    assert again==key and not selections[0]&selections[1] and len(selections[1])==768
    np.testing.assert_array_equal(observed['ids'],cal['ids'])
    assert sorted(observed)==['ids','y'] and second==desc


def test_changed_source_fails_before_projection(tmp_path,monkeypatch):
    sample,manifest = fixture(tmp_path,monkeypatch)
    manifest['matrix']['sha256'] = 'bad'
    with pytest.raises(ValueError,match='source'):
        reader.packet(tmp_path,tmp_path,'GSM123',sample,manifest,False)


def test_exclude_every_copy_of_colliding_cell_ids(tmp_path,monkeypatch):
    sample,manifest = fixture(tmp_path,monkeypatch)
    path = tmp_path/'HCC'/'ids.gz'
    with gzip.open(path,'wt') as out:
        out.write('id1\nid1\n'+''.join(f'id{j}\n' for j in range(2,900)))
    manifest['barcodes'].update(sha256=reader.digest(path),repeated_positions=2)
    def project(path,shape,features,cells):
        if len(features)==7:
            assert min(cells)>=2
        return np.ones((len(cells),len(features)),dtype=np.int32)
    monkeypatch.setattr(reader,'project',project)
    _,record,cal = reader.packet(tmp_path,tmp_path,'GSM123',sample,manifest,False)
    assert record['repeated_positions']==2 and record['eligible']==898
    assert 'id1' not in set(cal['reference_ids'])|set(cal['ids'])


def test_no_counts_before_registration_or_query_without_permission(tmp_path,monkeypatch):
    with pytest.raises(FileNotFoundError):
        reader.extract(tmp_path,tmp_path,'Chongqing',False)
    monkeypatch.setattr(reader,'check_design',lambda root:None)
    with pytest.raises(FileNotFoundError):
        reader.extract(tmp_path,tmp_path,'Chongqing',True)
    (tmp_path/'authorized.json').write_text(json.dumps({'banks':{'HCC':'a'}}))
    with pytest.raises(ValueError):
        reader.extract(tmp_path,tmp_path,'Chongqing',True)
    with pytest.raises(ValueError):
        reader.extract(tmp_path,tmp_path,'HCC',False)
