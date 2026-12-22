"""Reproduce the two CDK2/p21 acquisition rosters and disclose only requested labels."""
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import xml.etree.ElementTree as etree
import zlib

import numpy as np
from scipy import ndimage
from scipy.io import loadmat
import tifffile

from repeat_erk_baltimore_layout import matrix
from repeat_p21_cambridge_nuclei import nuclear_labels
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


STRATA=('cdk2inc','cdk2low','cdk2emerg')
FIELDS=[('boulder',str(i)) for i in range(1,9)]+[('london','WT'),('london','C41S')]


def split(site, field, ids):
    if len(set(ids))!=len(ids) or len(ids)<=32:
        raise ValueError('Insufficient uniquely identified receiving cells')
    ordered=sorted(range(len(ids)), key=lambda j:sha256(f'122|{site}|{field}|{ids[j]}'.encode()).digest())
    assignment=np.full(len(ids),-1)
    assignment[ordered[:32]]=np.arange(32)%4
    return assignment


def selected_mat_values(content, requested):
    # MATLAB stores a whole variable in one compressed byte stream. Inflate
    # its bytes, but unpack only the explicitly selected numerical elements.
    if content[126:128]!=b'IM':
        raise ValueError('Unrecognized MATLAB source')
    types={1:'b',2:'B',3:'h',4:'H',5:'i',6:'I',7:'f',9:'d',12:'q',13:'Q'}
    offset=128
    selected={}
    while offset<len(content):
        kind,size=struct.unpack_from('<II',content,offset)
        if kind==15:
            block=zlib.decompress(content[offset+8:offset+8+size])
            offset+=8+size
        elif kind==14:
            block=content[offset:offset+8+size]
            offset+=8+((size+7)//8)*8
        else:
            raise ValueError('Unexpected MATLAB matrix envelope')
        _,shape,name,fields=matrix(block,0)
        if name not in requested:
            continue
        encoding,nbytes,start=fields
        fmt='<'+types[encoding]
        width=struct.calcsize(fmt)
        if name in selected or shape[0]!=1 or nbytes!=shape[1]*width:
            raise ValueError('Unexpected label array dimensions or type')
        positions=requested[name]
        if any(j<0 or j>=shape[1] for j in positions):
            raise ValueError('Requested p21 outside registered trace')
        selected[name]=np.array([struct.unpack_from(fmt,block,start+j*width)[0] for j in positions])
    if set(selected)!=set(requested):
        raise ValueError('Missing registered antibody variable')
    return selected


def boulder_bytes(source,field):
    name=f'Fig_3_5/p21/Row_{field}_Col_10_allgoodcdk2cells.mat'
    return subprocess.check_output(['tar','-xOf',source/'boulder_map_Fig_3_5.partial',name])


def boulder(source,field):
    content=boulder_bytes(source,field)
    names=[k+v for k in STRATA for v in ('indices','traces','nucarea','frameofmitosis','framessincemitosis')]
    arrays=loadmat(io.BytesIO(content),variable_names=names)
    records=[]
    for k in STRATA:
        ids=arrays[k+'indices'].ravel().astype(int)
        reporter=arrays[k+'traces']; area=arrays[k+'nucarea']
        area_columns=1 if int(field)<=3 else 120
        if area.shape!=(len(ids),area_columns) or reporter.shape!=(len(ids),120):
            raise ValueError('Unexpected terminal reporter clock')
        np.testing.assert_array_equal(arrays[k+'frameofmitosis']+arrays[k+'framessincemitosis'],121)
        for j in range(len(ids)):
            ratio, size=reporter[j,-1],area[j,-1]
            if np.isfinite(ratio) and np.isfinite(size) and min(ratio,size)>0:
                records.append((ids[j],ratio,size,k,j))
    ids,ratio,size,groups,indices=map(np.asarray,zip(*sorted(records)))
    return dict(ids=ids,x=np.column_stack([ratio,size]),strata=groups,indices=indices),dict(matlab=sha256(content).hexdigest())


def london_sources(source,field):
    directory=source/'london_fixed_fig4d'
    registry=json.loads((directory/'native_verified.json').read_text())
    paths={};hashes={};position=set()
    for channel in ('hoechst33342','CDK2sensorGFP','HACy5','mRubyPCNA'):
        p=directory/f'p21-{field}-HA_{channel}.tif'
        row=next(r for r in registry if r['name']==p.name)
        h=digest(p)
        if h!=row['sha256']:raise ValueError('Original image differs from author manifest')
        with tifffile.TiffFile(p) as image:
            page=image.pages[0]
            meta={t.get('id'):t.get('value') for t in etree.fromstring(page.description).iter('prop')}
            if page.shape!=(735,735) or page.dtype!=np.uint16 or float(meta['spatial-calibration-x'])!=.681824 or float(meta['spatial-calibration-y'])!=.681824:
                raise ValueError('Different native optical geometry')
            position.add((meta['stage-position-x'],meta['stage-position-y']))
        paths[channel]=p;hashes[channel]=h
    if len(position)!=1:raise ValueError('Unregistered channel displacement')
    return paths,hashes


def london(source,field):
    paths,hashes=london_sources(source,field)
    dna=tifffile.imread(paths['hoechst33342']);cdk=tifffile.imread(paths['CDK2sensorGFP'])
    small=nuclear_labels(ndimage.zoom(dna,.681824/1.3,order=1))
    mask=ndimage.zoom(small,np.array(dna.shape)/small.shape,order=0)
    distance,indices=ndimage.distance_transform_edt(mask==0,return_indices=True)
    distance*=.681824
    nearest=mask[tuple(indices)]
    background=np.median(cdk[distance>7])
    rings=(distance>=2)&(distance<=5)
    cells=[]
    for obj in range(1,1+mask.max()):
        nucleus=mask==obj;ring=rings&(nearest==obj)
        area=nucleus.sum()*.681824**2
        if area<30 or area>400 or ring.sum()<20:continue
        nuclear=np.median(cdk[nucleus])-background
        cyto=np.median(cdk[ring])-background
        if min(nuclear,cyto)>0:
            cells.append((obj,cyto/nuclear,area,*ndimage.center_of_mass(nucleus)))
    ids,ratio,area,y,x=map(np.asarray,zip(*cells))
    return dict(ids=ids.astype(int),x=np.column_stack([ratio,area]),mask=mask,centers=np.column_stack([y,x])),hashes


def roster(folder):
    source=folder.parent/'p21_cdk2_source_qualification'
    records={}
    for site,field in FIELDS:
        group=site+'_'+field
        packet,raw=(boulder if site=='boulder' else london)(source,field)
        packet['fold']=split(site,field,packet['ids'])
        out=folder/'roster'/(group+'.npz');save_npz(out,packet)
        records[group]=dict(sha256=digest(out),cells=len(packet['ids']),sources=raw)
    save_json(folder/'roster.json',dict(groups=records,registration=digest(folder/'registration.md'),
              area_clock=digest(folder/'area_clock.md'),numeric_p21=0))


def labels(folder,mode):
    if mode not in ('calibration','evaluation'):raise ValueError('Unknown p21 label cut')
    from repeat_p21_cdk2_rank122_recovery import verify
    proof=verify(folder,'roster' if mode=='calibration' else 'issue')
    record=json.loads((folder/'roster.json').read_text())
    source=folder.parent/'p21_cdk2_source_qualification';outputs={}
    for site,field in FIELDS:
        group=site+'_'+field
        p=folder/'roster'/(group+'.npz')
        if digest(p)!=record['groups'][group]['sha256']:raise ValueError('Changed registered roster')
        with np.load(p) as arr:
            selected=np.flatnonzero(arr['fold']>=0 if mode=='calibration' else arr['fold']<0)
            ids=arr['ids'][selected]
            if site=='boulder':
                content=boulder_bytes(source,field)
                if sha256(content).hexdigest()!=record['groups'][group]['sources']['matlab']:
                    raise ValueError('Changed physical MATLAB file')
                strata=arr['strata'][selected];positions=arr['indices'][selected]
                lookup={k+'IF':positions[strata==k] for k in STRATA}
                decoded=selected_mat_values(content,lookup);raw=np.empty(len(ids))
                for k in STRATA:raw[strata==k]=decoded[k+'IF']
            else:
                images,raw_hashes=london_sources(source,field)
                if raw_hashes!=record['groups'][group]['sources']:raise ValueError('Different donor TIFFs')
                # The uncompressed TIFF is mapped without materializing the
                # image. Access only pixel coordinates belonging to this cut.
                antibody=tifffile.memmap(images['HACy5'],mode='r');mask=arr['mask']
                raw=np.asarray([np.median(antibody[mask==i]) for i in ids])
        out=folder/mode/(group+'.npz')
        save_npz(out,dict(ids=ids,y=raw))
        outputs[group]=dict(output=digest(out),requested=len(ids),finite=int(np.isfinite(raw).sum()))
    save_json(folder/(mode+'.json'),dict(source=proof['release'],groups=outputs))


if __name__=='__main__':
    mode,location=sys.argv[1:3]
    if mode=='roster':roster(Path(location))
    else:labels(Path(location),mode)
