"""Compare capped and original DNA segmentation on every frozen physical field."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
import tifffile

from repeat_p21_cambridge_nuclei import nuclear_labels,measure
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def paired_error(wells,feature,rng):
    lines=sorted({w['line'] for w in wells})
    differences=[]
    for line in lines:
        plates=defaultdict(list)
        for w in wells:
            if w['line']!=line:continue
            ref=w['author'][feature]
            old=abs(w['legacy'][feature]/ref-1)
            new=abs(w['updated'][feature]/ref-1)
            plates[w['plate']].append(old-new)
        differences.append(np.asarray([np.mean(v) for v in plates.values()]))
    mean=np.mean([v.mean() for v in differences])
    draws=np.mean([v[rng.integers(len(v),size=(4096,len(v)))].mean(axis=1) for v in differences],axis=0)
    return dict(mean_absolute_relative_error_reduction=float(mean),interval_95=np.quantile(draws,[.025,.975]).tolist())


def run(folder):
    primary=folder.parent/'p21_cambridge_external_93';geometry=primary/'field_geometry.json';source=primary/'input_images.json'
    source_info=json.loads(source.read_text());initial=json.loads((primary/'measurement_audit.json').read_text())
    old_meta=json.loads((primary/'cambridge_packet.json').read_text())
    if source_info['geometry']!=digest(geometry) or initial['decoded_p21_values'] or old_meta['query_p21_read']:
        raise ValueError('Different original optical inputs')
    field_receipts={};well_rows=defaultdict(list);masks=folder/'masks';masks.mkdir(exist_ok=True)
    for plate,record in json.loads(geometry.read_text())['plates'].items():
        for f in record['fields']:
            stem=f"{plate}_{f['well']}_{f['field']}";images=[primary/'native'/plate/f['channels'][k]['file'] for k in ('1','2')]
            if any(digest(p)!=source_info['files'][p.name] for p in images):raise ValueError(stem)
            note=masks/(stem+'.json');bank=note.with_suffix('.npz')
            if not note.exists():
                dna,prb=map(tifffile.imread,images);cut=float(np.percentile(dna,99.8))
                labels=nuclear_labels(np.minimum(dna,cut));raw=measure(labels,dna,prb)
                save_npz(bank,dict(labels=labels,raw=raw))
                save_json(note,dict(output=digest(bank),pipeline=digest(Path(__file__)),new_nuclei=len(raw),original_nuclei=old_meta['features_by_field'][stem]['cells'],
                        maximum=int(dna.max()),percentile_99_8=cut,fullscale_fraction=float(np.mean(dna==65535)),
                        median_area=float(np.median(raw[:,2])) if len(raw) else None))
            receipt=json.loads(note.read_text())
            if receipt['output']!=digest(bank) or receipt['pipeline']!=digest(Path(__file__)):raise ValueError(stem)
            field_receipts[stem]=receipt
            with np.load(bank) as b:well_rows[plate+'/'+f['well']].append(b['raw'])
    wells=[]
    for key,arrays in well_rows.items():
        raw=np.vstack(arrays);old=initial['measurements'][key];prb,dna,area=raw.T
        revised=[float(2*len(raw)),float(area.mean()),float((dna*1.3**2/area).mean()),float(prb.mean())]
        wells.append(dict(well=key,plate=key.split('/')[0],line=old['line'],author=old['author'],legacy=old['native'],updated=revised))
    summary={};rng=np.random.default_rng(93098)
    for name in ('both','HMEC','MCF7'):
        selected=[w for w in wells if name=='both' or w['line']==name];out={}
        for j,label in enumerate(('nuclei','area','mean_dna','mean_prb')):
            reference=[w['author'][j] for w in selected];r={}
            for mode in ('legacy','updated'):
                actual=[w[mode][j] for w in selected]
                r[mode]=dict(spearman=float(spearmanr(reference,actual).statistic),median_ratio=float(np.median(np.asarray(actual)/reference)))
            r.update(paired_error(selected,j,rng));out[label]=r
        summary[name]=out
    before=[v['original_nuclei'] for v in field_receipts.values()];after=[v['new_nuclei'] for v in field_receipts.values()]
    save_json(folder/'results.json',dict(inputs=digest(source),geometry=digest(geometry),registration=digest(folder/'registration.md'),
              original_measurement_audit=digest(primary/'measurement_audit.json'),fields=field_receipts,wells=wells,summary=summary,
              eligible_fields_before=int(np.sum(np.asarray(before)>=8)),eligible_fields_after=int(np.sum(np.asarray(after)>=8)),
              segmented_before=sum(before),segmented_after=sum(after),held_p21_values_decoded=0))


if __name__=='__main__':run(Path(sys.argv[1]))
