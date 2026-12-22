"""Recover the physical p27 study rosters without reading any held nuclear p27 value."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.stats import rankdata
import tifffile

from repeat_p21_cambridge_nuclei import check_manifest, measure, nuclear_labels
from repeat_p21_cambridge_score import missing_pixel_bytes, recover_short_frame
from repeat_p21_cambridge_source import WORKBOOK, eligibility, fetch, native_plate
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def split_well(well, ids, raw, family=99, exclude=()):
    valid = np.isfinite(raw).all(axis=1) & (raw[:,2] > 0)
    if len(exclude):valid &= ~np.isin(ids,list(exclude))
    ids, raw = ids[valid], raw[valid]
    if len(set(ids)) != len(ids):raise ValueError('Duplicated physical cell')
    if len(ids) < 64:return None
    rank = (rankdata(raw,axis=0)-.5)/len(ids)
    selected = sorted(range(len(ids)), key=lambda i: hashlib.sha256(f'{family}|{well}|{ids[i]}'.encode()).digest())[:128]
    return ids[selected], rank[selected], np.asarray(['calibration']*32+['held']*(len(selected)-32))


def choose_wells(positions, family=99, exclude=None):
    rows = []
    for (plate,line),wells in sorted(positions.items()):
        eligible = set(wells) - set((exclude or {}).get(plate,()))
        if not eligible:raise ValueError('No fresh PBS well on physical plate '+plate)
        selected = min(eligible, key=lambda w: hashlib.sha256(f'{family}|{plate}|{w}'.encode()).digest())
        rows.extend(dict(plate=plate,line=line,well=selected,field=j) for j in range(1,5))
    return rows


def sources(folder):
    return folder.parent/'sources_followup/barr_model/optical_sources'


def acquire(folder, stain='p27', family=99, exclude=None):
    source=sources(folder)/'london_sbiad1013'
    plates=eligibility(source/'Primary_analysis.xlsx',stain)
    position=choose_wells(plates,family,exclude)
    table=folder/'native'/(stain+'_directory.html')
    fetch(table,stain+'/')
    listed=set(re.findall(r'href="(\d+)/"',table.read_text()))
    if listed!={p for p,_ in plates}:raise ValueError('Workbook and original stain archive differ')
    def plate_info(p):
        return native_plate(folder,p,[row for row in position if row['plate']==p],stain)
    with ThreadPoolExecutor(3) as pool:
        geometry=dict(zip(sorted(listed),pool.map(plate_info,sorted(listed))))
    doc=dict(plates=geometry,registration=digest(folder/'registration.md'),workbook=WORKBOOK)
    total=check_manifest(doc,source/'independent_file_manifest.tsv',stain)
    if total!=448:raise ValueError('Incomplete series of 28 four-field, four-channel wells')
    save_json(folder/'field_geometry.json',doc)
    jobs=[(r['plate'],r['channels'][ch]['file']) for r in position for ch in ('1','2')]
    def image(job):
        plate,name=job;p=folder/'native'/plate/name;relative=stain+'/'+plate+'/'+name
        fetch(p,relative)
        checks=recover_short_frame(p,relative) if missing_pixel_bytes(p) else None
        return name,dict(sha256=digest(p),missing=missing_pixel_bytes(p),archive_checks=checks)
    with ThreadPoolExecutor(3) as pool:
        info=dict(pool.map(image,jobs))
    # A short frame may have been restored; hash the final physical bytes.
    for plate,name in jobs:info[name]['sha256']=digest(folder/'native'/plate/name)
    save_json(folder/'input_images.json',dict(geometry=digest(folder/'field_geometry.json'),files=info,channel_3_opened=False))


def write_roster(folder,site,rows,origin,coverage,stain='p27'):
    content=dict(ids=np.concatenate([x[0] for x in rows]),features=np.vstack([x[1] for x in rows]),
                 role=np.concatenate([x[2] for x in rows]),wells=np.concatenate([x[3] for x in rows]),
                 lines=np.concatenate([x[4] for x in rows]),fields=np.concatenate([x[5] for x in rows]))
    if len(set(content['ids']))!=len(content['ids']):raise ValueError('Repeated observation across wells')
    dst=folder/(site+'_roster.npz');save_npz(dst,content)
    save_json(dst.with_suffix('.json'),dict(source=origin,output=digest(dst),coverage=coverage,**{stain+'_decoded':0},
              registration=digest(folder/'registration.md'),features=['mean_pRB','integrated_DNA','nuclear_area']))


def unc(folder,family=99,excluded=(),stain='p27'):
    csv_file=sources(folder)/'p21_new_acquisitions/pdac_control.csv'
    with csv_file.open('rb') as binary:
        if hashlib.file_digest(binary,'md5').hexdigest()!='0d37c5ccb2783550f7d8ae251894563d':raise ValueError('Different UNC source')
    groups=defaultdict(list)
    with csv_file.open(newline='') as stream:
        reader=csv.reader(stream);head=next(reader)
        col=[head.index(k) for k in ('','cellline','WellID','condition','Int_Intg_pRB_nuc','Int_Intg_DNA_nuc','AreaShape_Area_nuc')]
        for row in reader:
            ident,line,well,condition,rb,dna,area=(row[i] for i in col)
            if condition=='control' and all(v for v in (rb,dna,area)) and float(area)>0:
                groups[(line,well)].append((ident,float(rb)/float(area),float(dna),float(area)))
    if len(groups)!=9:raise ValueError('Changed original nine control populations')
    assembled=[];coverage={}
    for (line,well),source_rows in sorted(groups.items()):
        key=f'{line}/{well}'
        ids=np.asarray([f'{key}/{r[0]}' for r in source_rows])
        raw=np.asarray([r[1:] for r in source_rows])
        chosen=split_well(key,ids,raw,family,excluded)
        eligible=np.isfinite(raw).all(axis=1)&(raw[:,2]>0)
        if len(excluded):eligible &= ~np.isin(ids,list(excluded))
        coverage[key]=int(eligible.sum())
        if chosen is not None:
            n=len(chosen[0]);assembled.append((*chosen,np.repeat(key,n),np.repeat(line,n),np.repeat('undocumented',n)))
    write_roster(folder,'unc',assembled,digest(csv_file),coverage,stain)


def cambridge(folder,family=99,stain='p27'):
    meta=folder/'field_geometry.json';geometry=json.loads(meta.read_text());receipt=json.loads((folder/'input_images.json').read_text())
    if receipt['geometry']!=digest(meta) or receipt['channel_3_opened']:raise ValueError('Changed optical source')
    assembled=[];coverage={};folder.joinpath('masks').mkdir(exist_ok=True)
    for plate,record in sorted(geometry['plates'].items()):
        field_ids=[];raw_fields=[]
        for field in record['fields']:
            line,well,index=field['line'],field['well'],field['field']
            key=f'{line}/{plate}/{well}';block=f'{key}/{index}'
            imgs=[folder/'native'/plate/field['channels'][ch]['file'] for ch in ('1','2')]
            if any(receipt['files'][p.name]['sha256']!=digest(p) for p in imgs):raise ValueError('Changed native input')
            if any(receipt['files'][p.name]['missing'] for p in imgs):
                coverage[block]={'available':False};continue
            mask=folder/'masks'/f'{plate}_{well}_{index}.npz'
            if not mask.is_file():
                dna,rb=map(tifffile.imread,imgs)
                if dna.shape!=(1076,1276) or rb.shape!=dna.shape:raise ValueError('Invalid native camera shape')
                capped=np.minimum(dna,np.percentile(dna,99.8))
                labels=nuclear_labels(capped);values=measure(labels,dna,rb)
                save_npz(mask,dict(labels=labels,raw=values))
            with np.load(mask) as native:values=native['raw']
            coverage[block]=dict(available=True,nuclei=len(values),mask=digest(mask))
            field_ids.extend(f'{block}/{obj+1}' for obj in range(len(values)))
            raw_fields.extend(values)
        chosen=split_well(key,np.asarray(field_ids),np.asarray(raw_fields).reshape(-1,3),family)
        if chosen is not None:
            ids=chosen[0];assembled.append((*chosen,np.repeat(key,len(ids)),np.repeat(line,len(ids)),
                                           np.asarray([i.rsplit('/',1)[0] for i in ids])))
    write_roster(folder,'cambridge',assembled,digest(folder/'input_images.json'),coverage,stain)


if __name__=='__main__':
    {'acquire':acquire,'cambridge':cambridge,'unc':unc}[sys.argv[1]](Path(sys.argv[2]))
