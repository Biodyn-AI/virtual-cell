"""Prepare untreated F147T RNA and freeze empirical and published-method rankings."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
import pandas as pd

from organoid_fitness_score import patient_means
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_organoid_adherent import STUDY as ADHERENT,FIT
from predict_organoid_recipient_calibration import components

STUDY='2026-12-05-f147t-colon'
RNA='42003_2025_7822_MOESM2_ESM.xlsx'
ASSAY='42003_2025_7822_MOESM3_ESM.xlsx'


def expression_axis(required,names,ensembl,annotation):
    direct=defaultdict(set);identities=defaultdict(set);aliases=defaultdict(set)
    stable=defaultdict(set)
    for i,(name,en) in enumerate(zip(names,ensembl)):
        if name:direct[name].add(i)
        if en:stable[en].add(i)
    for row in annotation.itertuples(index=False):
        mapping=set(direct.get(row.Symbol,()))
        for db in str(row.dbXrefs).split('|'):
            if db.startswith('Ensembl:'):mapping.update(stable.get(db.split(':',1)[1],()))
        if not mapping:continue
        identities[row.Symbol].update(mapping)
        for synonym in str(row.Synonyms).split('|'):
            if synonym!='-':aliases[synonym].update(mapping)
    out=np.full(len(required),-1)
    provenance=np.full(len(required),'missing',dtype='U20')
    used=set()
    for category,d in [('exact',direct),('gene_id',identities),('alias',aliases)]:
        candidates=defaultdict(list)
        for j,g in enumerate(required):
            positions=d.get(g,())
            if out[j]<0 and len(positions)==1:
                ix=next(iter(positions))
                if ix not in used:candidates[ix].append(j)
        for ix,js in candidates.items():
            if len(js)==1:
                out[js[0]]=ix;provenance[js[0]]=category;used.add(ix)
    return out,provenance


def query(root):
    study=root/'analyses'/STUDY;study.mkdir(parents=True,exist_ok=True)
    s=root/'source-archives'/STUDY;path=s/RNA
    w=load_workbook(path,read_only=True,data_only=True)['all data']
    rows=w.values;header=list(next(rows))
    group={'WT':'Empty Anchor Vector','KO':'TP53 Anchor Vector'}
    cols=[header.index(f'{g}_DMSO_Replicate_{i}_Gene_Expression_TPM') for g in group.values() for i in [1,2,3]]
    symbols=[];stable=[];values=[]
    for row in rows:
        symbols.append(str(row[0]).strip() if row[0] is not None else '')
        m=re.search(r'ENSG\d+',str(row[1]));stable.append(m.group() if m else '')
        values.append([float(row[i]) if row[i] is not None else np.nan for i in cols])
    values=np.asarray(values).T
    with np.load(root/'analyses/2026-11-30-organoid-fitness/org_inputs.npz') as b:
        required=b['genes'];median=np.exp2(np.median(b['expr'][~b['held']],axis=0).astype(float))-1
    info=pd.read_csv(root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz',sep='\t',usecols=['Symbol','Synonyms','dbXrefs'])
    pos,how=expression_axis(required,symbols,stable,info)
    present=pos>=0
    finite=np.isfinite(values[:,pos[present]]).all(0)
    present[np.flatnonzero(present)[~finite]]=False
    if present.mean()<.9 or (values[:,pos[present]]<0).any():raise ValueError('Insufficient measured nonnegative RNA coverage')
    tpm=np.broadcast_to(median,(6,len(required))).copy()
    tpm[:,present]=values[:,pos[present]]
    profiles=np.concatenate([tpm[:3].mean(0,keepdims=True),tpm[3:].mean(0,keepdims=True),tpm])
    ids=['F147T_WT','F147T_KO']+[f'F147T_{g}_RNA{i}' for g in group for i in (1,2,3)]
    np.savez_compressed(study/'query.npz',genes=required,tpm=profiles,ids=ids,tissues=np.repeat('Large Intestine',len(ids)))
    record=dict(source_sha256=digest(path),query_sha256=digest(study/'query.npz'),original_rows=len(values.T),
                measured=int(present.sum()),features=len(required),missing=required[~present].tolist(),
                mapping={h:int(sum((how==h)&present)) for h in ('exact','gene_id','alias')},
                raw_library_tpm_totals=np.nansum(values,axis=1).tolist(),ids=ids,columns=[header[c] for c in cols],
                state_rna_spearman=pd.DataFrame(tpm[:,present].T).corr(method='spearman').round(5).values.tolist())
    (study/'query.json').write_text(json.dumps(record,indent=2)+'\n')


def empirical(root):
    studies=root/'analyses';study=studies/STUDY;fit=studies/FIT
    with np.load(study/'query.npz') as q:
        genes,bank,names,weights,bins,_=components(studies,fit,q)
        registered=np.einsum('gm,mig->ig',weights[bins],np.stack([bank[n] for n in names])).astype('f4')
        labels=q['ids'];own=np.log2(1+q['tpm'][:,axis_map(q['genes'],genes)])
    params=studies/ADHERENT/'portable_parameters.npz'
    with np.load(params) as b:
        if not np.array_equal(b['genes'],genes):raise ValueError('Portable target axis mismatch')
        static=b['dome_anchor'];conventional=b['conventional_mean'];center=b['registered_center']
        bank['anchored_433']=(static+b['dome_weight']*(registered-center)).astype('f4')
        bank['static_dome_conventional']=np.broadcast_to(static,registered.shape)
        bank['conventional_mean']=np.broadcast_to(conventional,registered.shape)
        bank['format_half']=(conventional+.5*(registered-center)).astype('f4')
    bank['negative_own_log_tpm']=-own
    shrink=studies/'2026-12-05-organoid-gene-shrinkage/weights.npz'
    with np.load(shrink) as b:
        w=b['weights'][axis_map(b['genes'],genes)]
    bank['donor_trained_gene_shrinkage']=static+w*(bank['anchored_433']-static)
    dest=study/'empirical.npz'
    np.savez_compressed(dest,genes=genes,ids=labels,methods=list(bank),p=np.stack(list(bank.values())).astype('f4'))
    rec=dict(forecast_sha256=digest(dest),query_sha256=digest(study/'query.npz'),parameters_sha256=digest(params),
             secondary_shrinkage_sha256=digest(shrink),methods=list(bank),genes=len(genes))
    (study/'empirical_seal.json').write_text(json.dumps(rec,indent=2)+'\n')



def extra(root):
    from organoid_recipient_calibration_return import predict_return
    from predict_cell_fitness import organoid
    studies=root/'analyses';study=studies/STUDY;fit=studies/FIT
    bank={}
    with np.load(study/'query.npz') as q:
        for name in ['registered','precalibration']:
            genes,bank['sanger_return_'+name]=predict_return(root,fit,q,name)
        native_genes,native=organoid(studies/'2026-11-30-organoid-fitness',q,False,'registered')
        bank['sanger_native_rna']=native[:,axis_map(native_genes,genes)]
        ids=q['ids']
    with np.load(studies/'2026-11-30-organoid-assay/priors.npz') as b:
        j=axis_map(b['genes'],genes)
        for label,y,t in [('broad1046',b['ly'][:,j],b['lt']),('sanger100',b['oy'][:,j],b['ot'])]:
            for cohort,mask in [('all',np.ones(len(t),bool)),('intestine',t=='Large Intestine')]:
                if not mask.sum():raise ValueError('Missing colorectal source profiles')
                for kind,rule in [('mean',np.mean),('median',np.median)]:
                    level=rule(y[mask].astype(float),axis=0)
                    bank[f'{label}_{cohort}_{kind}']=np.broadcast_to(level,(len(ids),len(genes)))
    dest=study/'extra_forecasts.npz'
    np.savez_compressed(dest,genes=genes,ids=ids,methods=list(bank),p=np.stack(list(bank.values())).astype('f4'))
    (study/'extra_seal.json').write_text(json.dumps(dict(sha256=digest(dest),query_sha256=digest(study/'query.npz'),
        methods=list(bank),genes=len(genes)),indent=2)+'\n')

def finish(root):
    studies=root/'analyses';study=studies/STUDY;fit=studies/FIT
    if (root/'source-archives'/STUDY/ASSAY).exists() or (study/'global_seal.json').exists():
        raise ValueError('Forecasts must be sealed once and before obtaining assay measurements')
    empirical_seal=json.loads((study/'empirical_seal.json').read_text())
    if digest(study/'empirical.npz')!=empirical_seal['forecast_sha256'] or digest(study/'query.npz')!=empirical_seal['query_sha256']:
        raise ValueError('Original empirical forecast or RNA input changed')
    with np.load(study/'empirical.npz') as b:all_genes,ids,all_m,all_p=[b[k] for k in ('genes','ids','methods','p')]
    extra_file=study/'extra_forecasts.npz'
    if digest(extra_file)!=json.loads((study/'extra_seal.json').read_text())['sha256']:raise ValueError('Changed additional baselines')
    with np.load(extra_file) as b:
        if not np.array_equal(b['genes'],all_genes) or not np.array_equal(b['ids'],ids):raise ValueError('Incompatible extra baseline axes')
        all_m=np.r_[all_m,b['methods']];all_p=np.concatenate([all_p,b['p']])
    if len(set(all_m))!=len(all_m):raise ValueError('Duplicate forecast method')
    np.savez_compressed(study/'all_forecasts.npz',genes=all_genes,ids=ids,methods=all_m,p=all_p)
    with np.load(fit/'published/forecast.npz') as b:target=b['genes']
    full={k:v[:,axis_map(all_genes,target)] for k,v in zip(all_m,all_p)}
    with np.load(fit/'training.npz') as b:
        cal=b['cal_models'];groups=b['groups'][axis_map(b['ids'],cal)]
        recipient=b['train_y'][:,axis_map(b['genes'],target)]
    levels=full['conventional_mean'][0]
    for v in ['canonical','scrubbed']:
        new=study/'trplet'/v/'new_organoid_predictions.npz'
        old=studies/'2026-12-05-organoid-trplet'/('scrubbed' if v=='scrubbed' else '')/'all_predictions.npz'
        expected=json.loads((new.parent/'new_organoid_seal.json').read_text())
        if digest(new)!=expected['forecast_sha256']:raise ValueError('Changed TrPLet query')
        with np.load(new) as b:
            if not np.array_equal(b['ids'],ids):raise ValueError('TrPLet query labels changed')
            newp=b['p'][:,axis_map(b['genes'],target)]
        with np.load(old) as b:oldp=b['p'][np.ix_(axis_map(b['ids'],cal),axis_map(b['genes'],target))]
        train=patient_means(oldp,groups,np.unique(groups))
        full[v+'_trplet']=newp
        full[v+'_trplet_dome_offset']=newp+np.nanmedian(recipient-train,axis=0)
        for weight in (.5,1.):
            full[v+'_trplet_control_'+str(weight)]=levels+weight*(newp-train.mean(0))
    dest=study/'shared_forecasts.npz'
    np.savez_compressed(dest,genes=target,ids=ids,methods=list(full),p=np.stack(list(full.values())).astype('f4'))
    hashes={str(f.relative_to(study)):digest(f) for f in [dest,study/'query.npz',study/'empirical.npz',study/'extra_forecasts.npz',study/'all_forecasts.npz',*[study/'trplet'/v/'new_organoid_predictions.npz' for v in ['canonical','scrubbed']]]}
    import datetime
    (study/'global_seal.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=hashes,
                                         primary='anchored_433',shared_genes=len(target),all_genes=len(all_genes),methods=list(full)),indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=['query','empirical','extra','finish']);a.add_argument('root',type=Path)
    opt=a.parse_args();{'query':query,'empirical':empirical,'extra':extra,'finish':finish}[opt.stage](opt.root)
