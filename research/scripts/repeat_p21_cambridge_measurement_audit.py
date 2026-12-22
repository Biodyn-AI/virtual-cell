"""Use only non-p21 instrument controls to check the Cambridge source measurements."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
from scipy.stats import spearmanr

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def published_controls(book,wanted):
    observed={}
    with zipfile.ZipFile(book) as zipped:
        strings=[''.join(n.itertext()) for n in ET.fromstring(zipped.read('xl/sharedStrings.xml'))]
        with zipped.open('xl/worksheets/sheet1.xml') as sheet:
            for _,row in ET.iterparse(sheet,events=('end',)):
                if not row.tag.endswith('}row'):continue
                keep={}
                for cell in row:
                    col=cell.get('r','').rstrip('0123456789')
                    if col in {'B','C','D','K','M','Q','S'}:
                        v=cell.findtext('{*}v')
                        if v is not None:keep[col]=strings[int(v)] if cell.get('t')=='s' else v
                row.clear()
                key=(keep.get('B',''),keep.get('C','')+keep.get('D','').zfill(2))
                if key in wanted:
                    if key in observed:raise ValueError(('Duplicate well',key))
                    observed[key]=[float(keep[k]) for k in ('K','M','Q','S')]
    if set(observed)!=wanted:raise ValueError('Missing deposited physical controls')
    return observed


def audit(folder,source):
    geo=folder/'field_geometry.json';roster=folder/'cambridge_packet.json'
    geometry=json.loads(geo.read_text());registry=json.loads(roster.read_text())
    well_arrays=defaultdict(list);strata={};optics={}
    for plate,section in geometry['plates'].items():
        ids=[t for t in ('BP445/45','BP525/50','BP600/37')]
        shifts={}
        for marker in ids[1:]:
            delta=np.array(section['transforms'][ids[0]])-section['transforms'][marker]
            transform=delta.reshape(2,3)
            # Use full sensor dimensions before its physical 2×2 binning; divide shifts into TIFF pixels.
            corners=np.array([[x,y,1.] for x in (0,2552) for y in (0,2152)])
            shifts[marker]=float(np.max(np.linalg.norm(corners@transform.T,axis=1))/2.)
        optics[plate]=dict(maximum_dna_registration_shift_pixels=shifts,cameras=section['cameras'],date=section['acquisition'].split('T')[0])
        for field in section['fields']:
            key=plate,field['well'];stem=f"{plate}_{field['well']}_{field['field']}"
            mask=folder/'masks'/(stem+'.npz')
            if digest(mask)!=registry['masks'][stem]:raise ValueError(stem)
            with np.load(mask) as b:raw=b['raw']
            if len(raw):well_arrays[key].append(raw)
            strata[key]=field['line']
    reference=published_controls(source/'Primary_analysis.xlsx',set(strata))
    comparison={}
    for key in strata:
        if not well_arrays[key]:continue
        raw=np.vstack(well_arrays[key]);prb,dna,area=raw.T
        # Two of the four physical images from each well were sampled irrespective of yields.
        ours=[float(2*len(raw)),float(area.mean()),float((dna*1.3**2/area).mean()),float(prb.mean())]
        comparison['/'.join(key)]=dict(line=strata[key],native=ours,author=reference[key])
    groups={}
    for level in ('both','HMEC','MCF7'):
        selected=[v for v in comparison.values() if level=='both' or v['line']==level]
        ours=np.array([v['native'] for v in selected]);theirs=np.array([v['author'] for v in selected]);stats={}
        for j,k in enumerate(('nuclei','area','mean_dna','mean_prb')):
            stats[k]=dict(spearman=float(spearmanr(ours[:,j],theirs[:,j]).statistic),
                          median_ratio=float(np.median(ours[:,j]/theirs[:,j])))
        groups[level]=dict(wells=len(selected),metrics=stats)
    save_json(folder/'measurement_audit.json',dict(geometry=digest(geo),packet_registry=digest(roster),measurements=comparison,
              comparison=groups,geometry_per_plate=optics,decoded_p21_values=0))


if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
