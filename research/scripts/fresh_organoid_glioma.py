"""Recover GBmap glioblastoma expression and produce outcome-blind culture predictions."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import re

import fsspec
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,load_npz,save_npz

from f147t_colon_forecast import expression_axis
from fresh_organoid_gastric import fpkm_to_tpm, write_empirical
from organoid_trplet import digest

STUDY='2026-12-05-fresh-glioma'
ASSET='https://datasets.cellxgene.cziscience.com/230c8701-7291-4dd5-bf36-688490c681ee.h5ad'


def pool_counts(counts, donor, include, donors):
    if not (len(donor)==len(include)==counts.shape[0]) or len(donor)==0:
        raise ValueError('The cell annotations must describe each matrix row')
    if not np.isfinite(counts.data).all() or np.any(counts.data<0) or not np.equal(counts.data,np.rint(counts.data)).all():
        raise ValueError('Expected raw UMI counts')
    rows=np.flatnonzero(include)
    if np.any((donor[rows]<0)|(donor[rows]>=donors)):
        raise ValueError('A selected cell needs a declared donor')
    membership=csr_matrix((np.ones(len(rows),dtype=np.int64),(donor[rows],rows)),shape=(donors,counts.shape[0]))
    return (membership@counts.astype(np.int64)).toarray()


def strings(group, key):
    field=group[key]
    if isinstance(field,h5py.Dataset):return field.asstr()[:]
    codes=field['codes'][:];categories=field['categories'].asstr()[:]
    return np.where(codes>=0,categories[np.maximum(codes,0)],'')


def extract(root):
    study=root/'analyses'/STUDY;study.mkdir(parents=True,exist_ok=True)
    source=root/'source-archives'/STUDY;parts=source/'rna_parts';parts.mkdir(exist_ok=True)
    if (study/'query.npz').exists():raise ValueError('RNA has already been frozen')
    with fsspec.open(ASSET,block_size=8*1024**2) as raw,h5py.File(raw) as f:
        obs=f['obs']; selected=np.flatnonzero(strings(obs,'author')=='Richards2021')
        cells,donor_idx=np.unique(strings(obs,'donor_id')[selected],return_inverse=True)
        malignant=strings(obs,'annotation_level_1')[selected]=='Neoplastic'
        if len(selected)!=79178 or len(cells)!=17 or malignant.sum()!=44194:
            raise ValueError('The versioned Richards tissue or donor roster differs')
        raw_x=f['raw/X'];ptr=raw_x['indptr'][:];symbols=strings(f['raw/var'],'feature_name');stable=strings(f['raw/var'],'_index')
        counts=np.zeros((2,len(cells),len(symbols)),dtype=np.int64);ncells=np.zeros((2,len(cells)),dtype=np.int64)
        ranges=np.split(np.arange(len(selected)),np.flatnonzero(np.diff(selected)!=1)+1)
        checksums={}
        for block in ranges:
            for i in range(0,len(block),2048):
                local=block[i:i+2048];rows=selected[local];lo,hi=rows[0],rows[-1]+1
                dest=parts/f'rows_{lo}_{hi}.npz'
                if not dest.exists():
                    # Retain exactly the two published, contiguous Richards row ranges. No other study is read into this cohort.
                    entries=slice(ptr[lo],ptr[hi]);matrix=csr_matrix((raw_x['data'][entries],raw_x['indices'][entries],ptr[lo:hi+1]-ptr[lo]),shape=(len(rows),len(symbols)))
                    tmp=dest.with_name(dest.stem+'.partial.npz');save_npz(tmp,matrix);tmp.replace(dest)
                matrix=load_npz(dest);checksums[dest.name]=digest(dest)
                for n,mask in enumerate([malignant[local],np.ones(len(rows),bool)]):
                    counts[n]+=pool_counts(matrix,donor_idx[local],mask,len(cells))
                    ncells[n]+=np.bincount(donor_idx[local][mask],minlength=len(cells))
                print('Recovered',dest.name,flush=True)
        if ncells.sum(1).tolist()!=[44194,79178]:raise ValueError('Cell totals differ from original metadata')
        np.savez_compressed(source/'cell_axes.npz',selected=selected,donor_idx=donor_idx,malignant=malignant,genes=symbols.astype(str),stable=stable.astype(str),donors=cells.astype(str))
        checksums['../cell_axes.npz']=digest(source/'cell_axes.npz')
        np.savez_compressed(study/'raw_counts.npz',genes=symbols.astype(str),stable=stable.astype(str),counts=counts,ncells=ncells,donors=cells.astype(str))
        rec=dict(original=ASSET,original_bytes=raw.size,raw_parts=checksums,profile_sha256=digest(study/'raw_counts.npz'),neoplastic_cells=int(ncells[0].sum()),all_cells=int(ncells[1].sum()),donors=cells.tolist(),cells_per_donor=ncells.tolist())
        (study/'rna_recovery.json').write_text(json.dumps(rec,indent=2)+'\n')


def append_cultures(genes, ids, profiles, culture):
    if not np.array_equal(genes,culture['genes']):
        raise ValueError('The culture and tissue expression axes differ')
    all_ids=[*ids,*culture['ids']]
    matrix=np.vstack([profiles,culture['tpm']])
    if len(set(all_ids))!=len(all_ids) or matrix.shape!=(len(all_ids),len(genes)):
        raise ValueError('Each independent tissue or culture profile needs a unique label and a full row')
    return all_ids,matrix


def registry_overlaps(root,donors):
    source=root/'source-archives'/'2026-12-05-broad-organoid-cohort-metadata'
    registry=pd.DataFrame(json.loads((source/'depmap_model_metadata.json').read_text()))
    names=pd.DataFrame(json.loads((source/'model_alias_metadata.json').read_text()))
    registry['StrippedCellLineName']=names['StrippedCellLineName']
    def norm(text):return re.sub(r'[^A-Z0-9]','',str(text).upper())
    donor_set=set(donors);hits={}
    for model,row in registry.iterrows():
        fields=[row.CellLineName,row.StrippedCellLineName,str(row.CCLEName).split('_')[0]]
        for donor in donor_set.intersection(norm(f) for f in fields if pd.notna(f)):
            hits.setdefault(donor,[]).append((model,row.PatientID,row.OncotreeLineage))
    a=root/'analyses';passport=pd.read_csv(a/'2026-12-05-organoid-egf/raw/models.csv',keep_default_na=False)
    passport_hits={}
    for row in passport.itertuples():
        fields=[row.model_name,*re.split('[,;|]',row.synonyms)]
        for donor in donor_set.intersection(norm(f) for f in fields if f):
            passport_hits.setdefault(donor,[]).append((row.model_id,row.patient_id,row.tissue))
    with np.load(a/'2026-11-30-organoid-assay/priors.npz') as b:
        line_ids=set(b['line_ids']);patient_ids=set(b['line_patients']);sanger_patients=set(b['org_patients'])
    with np.load(a/'2026-12-05-organoid-trplet/train.npz') as b:trp=list(b['lines'])
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as b:sanger_train=set(b['patient'])
    return dict(broad_model_alias_matches=hits,sanger_model_alias_matches=passport_hits,
                broad_historical=[d for d,models in hits.items() if any(m in line_ids or p in patient_ids for m,p,_ in models)],
                trplet_historical=[d for d,models in hits.items() if any(m in trp for m,_,_ in models)],
                trplet_literal=sorted(donor_set.intersection(norm(str(x).split('_')[0]) for x in trp)),
                sanger_historical=[d for d,models in passport_hits.items() if any(p in sanger_patients or p in sanger_train for _,p,_ in models)],
                limitation='Identifier and documented synonym match across the public registries. Unpublished aliases cannot be excluded.')


def query(root):
    a=root/'analyses'; study=a/STUDY
    if (study/'query.npz').exists():raise ValueError('The RNA query already exists')
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as b:
        genes=b['genes'];median=np.exp2(np.median(b['expr'][~b['held']],axis=0).astype(float))-1
    annotation=pd.read_csv(root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz',sep='\t',usecols=['Symbol','Synonyms','dbXrefs'])
    with np.load(study/'raw_counts.npz') as b:
        positions,how=expression_axis(genes,b['genes'],b['stable'],annotation); present=positions>=0
        if present.mean()<.85:raise ValueError('Insufficient model RNA coverage')
        eligible=b['ncells'][0]>=50;donors=b['donors'][eligible];counts=b['counts'][:,eligible];cell_counts=b['ncells'][:,eligible]
    profiles=[];ids=[]
    for key,source in zip(['neoplastic','all'],counts):
        for donor,values in zip(donors,source):
            abundance=fpkm_to_tpm(values);query_rna=median.copy();query_rna[present]=abundance[positions[present]]
            profiles.append(query_rna);ids.append(key+'_'+donor)
    with np.load(study/'culture_queries.npz') as culture:
        ids,profiles=append_cultures(genes,ids,profiles,culture)
    np.savez_compressed(study/'query.npz',genes=genes,tpm=profiles,ids=ids,tissues=np.repeat('CNS/Brain',len(ids)))
    rec=dict(raw_sha256=digest(study/'raw_counts.npz'),culture_sha256=digest(study/'culture_queries.npz'),query_sha256=digest(study/'query.npz'),
             tissue_assay='3-prime UMI counts per million',donors=donors.tolist(),ids=ids,cells_by_profile=cell_counts.tolist(),model_features=len(genes),measured=int(present.sum()),
             absent=genes[~present].tolist(),matching={k:int(sum(how==k)) for k in np.unique(how)},overlap=registry_overlaps(root,{i.split('_',1)[1] for i in ids}))
    (study/'query.json').write_text(json.dumps(rec,indent=2)+'\n')


def freeze(root):
    study=root/'analyses'/STUDY
    if (study/'global_seal.json').exists() or any((root/'source-archives'/STUDY).glob('assay_*')):raise ValueError('Outcome phase already started')
    write_empirical(root/'analyses',study,'CNS/Brain')


def seal(root):
    study=root/'analyses'/STUDY;source=root/'source-archives'/STUDY
    if (study/'global_seal.json').exists() or any(source.glob('assay_*')):raise ValueError('Target outcomes or a seal are already present')
    files=['query.npz','empirical.npz','weke/native-forecasts.npz','trplet/canonical/new_organoid_predictions.npz','nomination_fresh_glioma.npz','cns_predictions.npz']
    hashes={name:digest(study/name) for name in files}
    with np.load(study/files[0]) as q:ids=q['ids']
    for name in files[1:]:
        with np.load(study/name) as b:np.testing.assert_array_equal(b['ids'],ids)
    for name,receipt,key in [(files[2],'weke/native-seal.json','forecasts_sha256'),(files[3],'trplet/canonical/new_organoid_seal.json','forecast_sha256'),(files[4],'nomination_fresh_glioma.json','sha256'),(files[5],'cns_seal.json','sha256')]:
        record=json.loads((study/receipt).read_text())
        if record[key]!=hashes[name] or ('query_sha256' in record and record['query_sha256']!=hashes['query.npz']):
            raise ValueError(f'The forecast integrity check failed for {name}')
    docs=Path(__file__).resolve().parents[1]/'docs'
    metadata=dict(utc=datetime.now(timezone.utc).isoformat(),files=hashes,ids=ids.tolist(),outcome_exposure='Methods and registry descriptions only. Neither screen data table was downloaded or opened.',
                  protocols={p.name:digest(p) for p in (docs/'fresh_organoid_glioma_plan.md',docs/'fresh_organoid_glioma_culture_controls.md',docs/'fresh_organoid_glioma_cns_model.md')},
                  RNA_receipts={p.name:digest(p) for p in (study/'query.json',study/'culture_queries.json',study/'rna_recovery.json')})
    (study/'global_seal.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['extract','query','freeze','seal']);parser.add_argument('root',type=Path)
    args=parser.parse_args();{'extract':extract,'query':query,'freeze':freeze,'seal':seal}[args.stage](args.root)
