"""Reconstruct the Cambridge three-feature packet from DNA and pRB alone."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed
import tifffile

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def nuclear_labels(dna):
    """Split touching DNA-positive objects, remove borders and assign row-major object IDs."""
    image=dna.astype(np.float32)
    foreground=ndimage.gaussian_filter(image-ndimage.gaussian_filter(image,18),1)
    positive=foreground[foreground>0]
    if not len(positive) or positive.min()==positive.max():
        return np.zeros(dna.shape,np.uint16)
    binary=ndimage.binary_fill_holes(foreground>threshold_otsu(positive))
    distance=ndimage.distance_transform_edt(binary)
    centers=peak_local_max(distance,min_distance=5,labels=binary.astype(np.uint8),exclude_border=False)
    markers=np.zeros(dna.shape,np.int32)
    markers[tuple(centers.T)]=np.arange(1,len(centers)+1)
    labels=watershed(-distance,markers,mask=binary)
    count=np.bincount(labels.ravel())
    keep=count*1.3**2>30
    keep[np.unique(np.concatenate([labels[0],labels[-1],labels[:,0],labels[:,-1],[0]]))]=False
    objects,first=np.unique(labels.ravel(),return_index=True)
    ordered=objects[np.argsort(first)]
    ordered=ordered[keep[ordered]]
    if len(ordered)>65535:raise ValueError('Too many segmented nuclei for mask encoding')
    mapping=np.zeros(len(count),np.uint16)
    mapping[ordered]=np.arange(1,len(ordered)+1)
    return mapping[labels]


def measure(labels,dna,prb):
    codes=labels.ravel()
    sizes=np.bincount(codes)[1:]
    return np.column_stack([np.bincount(codes,weights=prb.ravel())[1:]/sizes,
                            np.bincount(codes,weights=dna.ravel())[1:],sizes*1.3**2])


def check_manifest(geometry, deposited, stain='p21'):
    wanted={}
    for plate,record in geometry['plates'].items():
        for field in record['fields']:
            for ch,c in field['channels'].items():
                name=stain+'/'+plate+'/'+c['file']
                wanted[name]=(plate,field['well'],str(field['field']),ch,field['line'])
    observed={}
    with deposited.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            name=row['Files']
            if name in wanted:
                actual=tuple(row[k] for k in ('Plate ID','Well number','Field','Channel','Cell Line'))
                if name in observed or actual!=wanted[name]:raise ValueError(('Invalid independent source index',name,actual))
                observed[name]=actual
    if set(observed)!=set(wanted):raise ValueError(('Missing manifest images',sorted(set(wanted)-set(observed))[:5]))
    return len(wanted)


def build(folder,source):
    geom=folder/'field_geometry.json';images=folder/'input_images.json'
    registry=json.loads(geom.read_text());files=json.loads(images.read_text())
    if files['geometry']!=digest(geom) or files['held_p21_files'] or registry['p21_values_decoded']:
        raise ValueError('Unverified receiving inputs')
    manifest=source/'independent_file_manifest.tsv'
    total=check_manifest(registry,manifest)
    controls={}; selected=[]; paths={}; study=folder.parent/'p21_external_transfer_88'
    masks=folder/'masks';masks.mkdir(exist_ok=True)
    for plate,group in registry['plates'].items():
        for field in group['fields']:
            stem=f"{plate}_{field['well']}_{field['field']}"; fileset=field['channels']
            record=masks/(stem+'.npz');side=record.with_suffix('.json')
            inputs=[folder/'native'/plate/fileset[k]['file'] for k in ('1','2')]
            sources=[digest(p) for p in inputs]
            if any(files['files'][p.name]!=v for p,v in zip(inputs,sources)):raise ValueError(stem)
            if not side.is_file():
                dna,prb=map(tifffile.imread,inputs)
                if any(a.shape!=(1076,1276) or a.dtype!=np.uint16 for a in (dna,prb)):
                    raise ValueError(('Invalid optical images',stem))
                labels=nuclear_labels(dna);raw=measure(labels,dna,prb)
                save_npz(record,dict(labels=labels,raw=raw))
                save_json(side,dict(inputs=sources,bank=digest(record),cells=len(raw),
                                    pipeline=digest(Path(__file__))))
            meta=json.loads(side.read_text())
            if meta['bank']!=digest(record) or meta['inputs']!=sources or meta['pipeline']!=digest(Path(__file__)):
                raise ValueError('Different stored mask or inputs')
            with np.load(record) as b:raw=b['raw']
            key=(plate,field['well'],str(field['field']));prefix='|'.join(key)
            paths[stem]=meta['bank'];controls[stem]=dict(cells=len(raw),feature_means=raw.mean(axis=0).tolist() if len(raw) else [])
            if len(raw)<8:continue
            features=(rankdata(raw,axis=0)-.5)/len(raw)
            labels=sorted(range(1,len(raw)+1),key=lambda obj:hashlib.sha256(f'93|{prefix}|{obj}'.encode()).digest())[:16]
            for obj in labels:
                selected.append((field['line'],plate,field['well'],field['field'],obj,features[obj-1],raw[obj-1]))
    train=study/'harvard_packet.npz'
    if digest(train)!=json.loads(train.with_suffix('.json').read_text())['packet']:raise ValueError('Changed original source')
    with np.load(train) as b: packet={k:b[k] for k in ('x','y','features','train_ids')}
    ids=np.asarray(['/'.join(map(str,row[:5])) for row in selected])
    if len(set(ids))!=len(ids) or not len(ids):raise ValueError('Invalid physical object identifiers')
    packet.update(ids=ids,q=np.stack([r[5] for r in selected]),raw=np.stack([r[6] for r in selected]),
                  fields=np.asarray(['/'.join(map(str,row[:4])) for row in selected]))
    dest=folder/'cambridge_packet.npz';save_npz(dest,packet)
    save_json(dest.with_suffix('.json'),dict(packet=digest(dest),query_p21_read=0,source_packet=digest(train),
            registration=digest(folder/'registration.md'),geometry=digest(geom),input_receipt=digest(images),
            catalogued_files=total,archive_catalog=digest(manifest),masks=paths,features_by_field=controls,query_cells=len(ids)))


if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
