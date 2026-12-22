"""Synthetic held counts are deliberately unreadable until their own split is tested."""
import csv
import gzip
from hashlib import sha256
import json

import h5py
import numpy as np
import pytest

from scripts.repeat_external_audit import audit


MARKERS = 'CD3 CD25 CD27 CD45RO CD69 CD127 CD279 CD4 CD8 CD14 CD19 CD56 CD45RA'.split()


def example(root,site,outcomes=False,*,conflict=False):
    dest = root/'packets'
    dest.mkdir()
    token = site+'-opaque'
    if site=='CAVA':
        person,pool = '42','Plate1and2'
        cells = [f'index{i}' for i in range(897)]
    else:
        person,pool = 'XHLT2-HS7-BLE1','XHLT2-POOL-DB8'
        cells = [f'{pool}-SCG{i%2+1}_B{i}' for i in range(897)]
    roster = {token:dict(person=person,pool=pool,eligible=896)}
    order = sorted(cells[:-1],key=lambda k:sha256(f'surface-v1/{site}/{person}/{pool}/{k}'.encode()).digest())
    refs,queries = order[:128],order[128:]
    needed = set(queries if outcomes else refs)
    x = {key:np.arange(7,dtype=np.int32)+i for i,key in enumerate(cells)}
    x[cells[-1]][:] = 0
    y = {key:np.arange(6,dtype=np.int32)+2*i for i,key in enumerate(cells)}
    packet = dict(ids=queries)
    if outcomes:
        packet['y'] = np.stack([y[k] for k in queries])
    else:
        packet.update(reference_ids=refs,x=np.stack([x[k] for k in refs]),
                      query=np.stack([x[k] for k in queries]),y=np.stack([y[k] for k in refs]))
    np.savez(dest/token,**packet)

    if site=='CAVA':
        headers = ['Cell_Index']+[m+'|test|tag|pAbO' for m in MARKERS[::-1]]
        (root/'cava.json').write_text(json.dumps(dict(headers=headers)))
        with gzip.open(root/'GSE190570_Metadata.csv.gz','wt') as f:
            w = csv.writer(f)
            w.writerow(['Cell_Index','Pat_ID','Plate_ID','SampleTags','irrelevant'])
            for key in cells+['unlinked','dupmeta','dupmeta','dupraw']:
                w.writerow([key,'NA' if key=='unlinked' else person,
                            'other' if conflict and key==cells[0] else pool,'tag',''])
        with gzip.open(root/'GSE190570_Antibodies_Raw.csv.gz','wt') as f:
            w = csv.writer(f)
            w.writerow(headers)
            for key in cells[::-1]:
                values = list(x[key])+(list(y[key]) if key in needed else ['held']*6)
                w.writerow([key,*values[::-1]])
            for key in ('unlinked','dupmeta','dupraw','dupraw'):
                w.writerow([key,*(['ignored']*13)])
    else:
        tags = ['anti-human-'+m+'-TotalSeqC' for m in MARKERS]
        tags[5] = 'anti-human-CD127-(IL-7Ralpha)-TotalSeqC'
        names = {}
        with (root/'immuno_keys.tsv').open('w') as stream:
            w = csv.writer(stream,delimiter='\t')
            w.writerow(['library','barcode','specimen','visit'])
            for i in range(2):
                lib = f'{pool}-SCG{i+1}'
                subset = cells[i::2][::-1]
                for key in subset:
                    w.writerow([lib,key.split('_')[1],person,'baseline'])
                w.writerow([lib,'later','XHLT2-HS7-AAE6','followup'])
                raw = [np.r_[x[k],y[k] if k in needed else [np.nan]*6] for k in subset]
                raw.append(np.full(13,np.nan))
                counts = np.asarray(raw)[:,::-1]
                cell,row = np.nonzero(counts)
                filename = f'GSM9{i}_{lib}_ADT.h5'
                names[filename] = 'digest'
                with h5py.File(root/filename,'w') as h:
                    m = h.create_group('matrix')
                    m['features/name'] = np.asarray(tags[::-1],dtype='S')
                    m['barcodes'] = np.asarray(subset+[lib+'_later'],dtype='S')
                    m['indices'] = row
                    m['indptr'] = np.r_[0,np.bincount(cell,minlength=len(counts)).cumsum()]
                    m['data'] = counts[cell,row]
        (root/'immuno.json').write_text(json.dumps(dict(features=tags,files=names)))
    return dest,roster,token,packet


@pytest.mark.parametrize('site',['CAVA','Immuno'])
@pytest.mark.parametrize('outcomes',[False,True])
def test_independent_join_does_not_convert_other_split(tmp_path,site,outcomes):
    dest,roster,token,packet = example(tmp_path,site,outcomes)
    report = audit(tmp_path,site,roster,dest,outcomes=outcomes)
    assert report==dict(participants=1,visible_values=896*7,reference_values=128*6,
                        query_cells=768,query_values=768*6 if outcomes else 0,
                        batch_sizes={roster[token]['pool']:1})
    packet['y'][0,0] += 1
    np.savez(dest/token,**packet)
    with pytest.raises(ValueError):
        audit(tmp_path,site,roster,dest,outcomes=outcomes)


@pytest.mark.parametrize('change',['ids','dtype','extra','missing','eligible','pool','conflict'])
def test_changed_selection_or_archive_is_rejected(tmp_path,change):
    dest,roster,token,packet = example(tmp_path,'CAVA',conflict=change=='conflict')
    if change=='ids':
        packet['ids'].reverse()
    elif change=='dtype':
        packet['query'] = packet['query'].astype(float)
    elif change=='extra':
        packet['extra'] = 1
    elif change=='missing':
        roster.clear()
    elif change=='eligible':
        roster[token]['eligible'] += 1
    elif change=='pool':
        roster[token]['pool'] = 'another'
    np.savez(dest/token,**packet)
    with pytest.raises(ValueError):
        audit(tmp_path,'CAVA',roster,dest)


def test_singleton_collision_excludes_entire_tag_before_matching_counts(tmp_path):
    dest,roster,_,_ = example(tmp_path,'CAVA')
    with gzip.open(tmp_path/'GSE190570_Metadata.csv.gz','at') as meta, \
            gzip.open(tmp_path/'GSE190570_Antibodies_Raw.csv.gz','at') as raw:
        rows,counts = csv.writer(meta),csv.writer(raw)
        for i in range(896):
            rows.writerow([f'other{i}','77','Plate1and2','shared',''])
            counts.writerow([f'other{i}',*(['ignored']*13)])
        # This person has no matching antibody row, but the tag is still ambiguous.
        rows.writerow(['singleton','78','Plate1and2','shared',''])
    assert audit(tmp_path,'CAVA',roster,dest)['participants']==1
