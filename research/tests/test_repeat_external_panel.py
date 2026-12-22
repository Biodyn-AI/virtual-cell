"""Synthetic raw panels with invalid values in every masked target cell."""
import csv
import gzip
from hashlib import sha256
import json

import h5py
import numpy as np
import pytest

from scripts.repeat_external_panel import packets


MARKERS = 'CD3 CD25 CD27 CD45RO CD69 CD127 CD279 CD4 CD8 CD14 CD19 CD56 CD45RA'.split()
IMMUNO = ['anti-human-'+name+('-' if name!='CD127' else '-(IL-7Ralpha)-')+'TotalSeqC'
          for name in MARKERS]


def expected(site,person,group,keys,outcomes):
    ranked = sorted(keys,key=lambda cell:sha256(f'surface-v1/{site}/{person}/{group}/{cell}'.encode()).digest())
    return ranked,set(ranked[128:896] if outcomes else ranked[:128])


def cava(root,outcomes=False,*,n=897,conflict='',invalid=None):
    keys = [f'{j:05}' for j in range(n)]
    ranked,allowed = expected('CAVA','007','Plate1and2',keys,outcomes)
    labels = [[k,'007','Plate1and2','T1'] for k in keys+['zero','metadata','raw','missing']]
    labels.extend([['metadata','NA','Plate1and2','T1'],['orphan','NA','Plate1and2','T1']])
    if conflict=='plate':
        labels[0][2]='Plate3and4'
    if conflict=='other_tag':
        labels[0][3]='T2'
    if conflict=='tag':
        # A conflicting singleton exists only in metadata. Its shared tag
        # invalidates all cells attributed to 007 before checking eligibility.
        labels.append(['unlinked','008','Plate1and2','T1'])
    with gzip.open(root/'GSE190570_Metadata.csv.gz','wt') as f:
        writer = csv.writer(f)
        writer.writerow(['Cell_Index','Pat_ID','Plate_ID','SampleTags'])
        writer.writerows(labels)
    features = [f'{key}|tag{i}' for i,key in enumerate(MARKERS)]
    header = ['Cell_Index','CD45|unused',*features[::-1]]
    (root/'cava.json').write_text(json.dumps({'headers':header}))
    with gzip.open(root/'GSE190570_Antibodies_Raw.csv.gz','wt') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for key in reversed(keys+['zero','raw','raw','metadata','orphan']):
            x = [int(key)+j+1 for j in range(7)] if key.isdigit() else [0 if key=='zero' else 1]*7
            if key=='00000' and invalid is not None:
                x[0]=invalid
            y = [f'{int(key)+j+8}.0' for j in range(6)] if key in allowed else ['masked']*6
            writer.writerow([key,'masked',*reversed(x+y)])
    return ranked


def immuno(root,outcomes=False,*,other_group=9,change_feature=False):
    libraries = ['XHLT2-POOL-DB9-SCG1',f'XHLT2-POOL-DB{other_group}-SCG2']
    keys = [f'{libraries[j%2]}_{j:05}' for j in range(897)]
    ranked,allowed = expected('Immuno','XHLT2-HS7-BLE1','XHLT2-POOL-DB9',keys,outcomes)
    files = {}
    with (root/'immuno_keys.tsv').open('w') as stream:
        writer = csv.writer(stream,delimiter='\t')
        writer.writerow(['library','barcode','specimen','visit'])
        for i,lib in enumerate(libraries):
            ids = keys[i::2]+[lib+'_'+k for k in ('zero','follow','dup','dup','meta')]
            for key in sorted(set(ids))+[lib+'_meta']:
                visit = key.endswith('_follow')
                writer.writerow([lib,key.split('_')[1],'XHLT2-HS7-'+('AAE6' if visit else 'BLE1'),
                                 'followup' if visit else 'baseline'])
            # Reverse feature order, omit structural zeros and poison off-split counts.
            counts = np.full((len(ids),14),-1,dtype=np.int32)
            for j,key in enumerate(ids):
                suffix = key.split('_')[1]
                if suffix.isdigit():
                    counts[j,:7] = np.arange(1,8)+int(suffix)
                    if key in allowed:
                        counts[j,7:13] = np.arange(8,14)+int(suffix)
                elif suffix=='zero':
                    counts[j,:7] = 0
            counts = counts[:,::-1]
            row,feature = np.nonzero(counts)
            name = f'GSM123{i}_{lib}_ADT.h5'
            files[name] = 'synthetic'
            with h5py.File(root/name,'w') as h:
                m = h.create_group('matrix')
                features = ['other',*IMMUNO[::-1]]
                if change_feature:
                    features[-1]='anti-human-CD3-other'
                m['features/name'] = np.array(features,dtype='S')
                m['barcodes'] = np.array(ids,dtype='S')
                m['shape'] = counts.T.shape
                m['indptr'] = np.r_[0,np.cumsum((counts!=0).sum(axis=1))].astype('uint64')
                m['indices'] = feature
                m['data'] = counts[row,feature]
    (root/'immuno.json').write_text(json.dumps(dict(features=IMMUNO,files=files)))
    return ranked


@pytest.mark.parametrize('outcomes',[False,True])
@pytest.mark.parametrize('site,source,person,group',[
    ('CAVA',cava,'007','Plate1and2'),('Immuno',immuno,'XHLT2-HS7-BLE1','XHLT2-POOL-DB9')])
def test_hash_split_only_reads_authorized_cells(tmp_path,site,source,person,group,outcomes):
    ranked = source(tmp_path,outcomes)
    (record,) = packets(tmp_path,site,outcomes=outcomes)
    assert record[:3]==(person,group,897)
    packet = record[3]
    assert packet['ids'].dtype.kind=='U'
    np.testing.assert_array_equal(packet['ids'],ranked[128:896])
    values = np.array([int(key.split('_')[-1]) for key in ranked])[:,None]+np.arange(1,14)
    if outcomes:
        assert set(packet)=={'ids','y'}
        np.testing.assert_array_equal(packet['y'],values[128:896,7:])
    else:
        assert set(packet)=={'ids','reference_ids','x','query','y'}
        np.testing.assert_array_equal(packet['reference_ids'],ranked[:128])
        np.testing.assert_array_equal(packet['x'],values[:128,:7])
        np.testing.assert_array_equal(packet['query'],values[128:896,:7])
        np.testing.assert_array_equal(packet['y'],values[:128,7:])
    assert all(v.dtype==np.int32 for k,v in packet.items() if not k.endswith('ids'))
    with pytest.raises(ValueError):
        list(packets(tmp_path,site,outcomes=not outcomes))


@pytest.mark.parametrize('n',[895,896])
def test_minimum_and_duplicate_exclusion(tmp_path,n):
    cava(tmp_path,n=n)
    assert len(list(packets(tmp_path,'CAVA')))==int(n==896)


@pytest.mark.parametrize('conflict',['plate','other_tag'])
def test_cava_ambiguous_assignments(tmp_path,conflict):
    cava(tmp_path,conflict=conflict)
    with pytest.raises(ValueError):
        list(packets(tmp_path,'CAVA'))


def test_shared_tag_excludes_the_whole_group_before_linkage(tmp_path):
    cava(tmp_path,conflict='tag')
    assert not list(packets(tmp_path,'CAVA'))


@pytest.mark.parametrize('invalid',['0.1','-1','NaN','2147483648'])
def test_cava_noncounts_are_errors(tmp_path,invalid):
    cava(tmp_path,invalid=invalid)
    with pytest.raises(ValueError):
        list(packets(tmp_path,'CAVA'))


@pytest.mark.parametrize('changes',[dict(other_group=10),dict(change_feature=True)])
def test_immuno_no_cross_pool_or_approximate_match(tmp_path,changes):
    immuno(tmp_path,**changes)
    with pytest.raises(ValueError):
        list(packets(tmp_path,'Immuno'))


def test_requires_known_site_and_explicit_boolean(tmp_path):
    with pytest.raises(ValueError):
        list(packets(tmp_path,'unknown'))
    with pytest.raises(ValueError):
        list(packets(tmp_path,'CAVA',outcomes='False'))
