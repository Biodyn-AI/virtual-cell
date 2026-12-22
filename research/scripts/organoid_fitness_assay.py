"""Predict cross-assay organoid fitness using an independently measured cell-line reference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile
import io

import numpy as np
import pandas as pd

from organoid_fitness_published import BROAD,SANGER,member,match_symbols


def center_mix_weight(line, org, truth):
    """Estimate the fraction of organoid-specific signal from deviations among source patients."""
    a = line - line.mean(0)
    b = org - org.mean(0)
    y = truth - truth.mean(0)
    direction = b - a
    denom = (direction**2).sum(0)
    return np.clip((direction*(y-a)).sum(0)/(denom+1e-12),0,1)


def transport(anchor, line_delta, organoid_delta, weight):
    return anchor + (1-weight)*line_delta + weight*organoid_delta


def ridge_rna(x, y, query, penalties):
    """Dual ridge avoids fitting one covariance matrix per gene."""
    mu = x.mean(0)
    sigma = np.maximum(x.std(0),.1)
    a = (x-mu)/sigma
    b = (query-mu)/sigma
    gram = a @ a.T / x.shape[1]
    cross = b @ a.T / x.shape[1]
    values, vectors = np.linalg.eigh(gram.astype(float))
    mean = y.mean(0)
    projections = vectors.T @ (y-mean)
    kernel = cross @ vectors
    return {c:(mean+(kernel/(np.maximum(values,0)+c))@projections).astype('f4') for c in penalties}


def tissues(frame):
    labels=frame.OncotreeLineage.copy()
    labels=labels.replace({'Bowel':'Large Intestine','Ovary/Fallopian Tube':'Ovary'})
    upper=labels.eq('Esophagus/Stomach')
    labels.loc[upper & frame.OncotreeCode.eq('ESCA')]='Esophagus'
    labels.loc[upper & frame.OncotreeCode.isin(['STAD','DSTAD'])]='Stomach'
    return labels.fillna('Unknown').to_numpy(str)


def queries(source,org_dir,folder):
    with np.load(org_dir/'org_inputs.npz') as d:
        genes=d['genes']
        fills=np.median(d['expr'][~d['held']],axis=0)
    info=pd.read_csv(source/'Homo_sapiens.gene_info.gz',sep='\t',usecols=['GeneID','Symbol','Synonyms'])
    with zipfile.ZipFile(source/'validation.zip') as z:
        def array(name):return np.load(io.BytesIO(z.read(member(z,BROAD+'inputs/'+name))))
        ids=array('external_model_ids.npy').astype(str)
        x=array('X3D_expression.npy')
        index=match_symbols(genes,array('expression_gene_keys.npy'),info)
        registry=pd.read_csv(z.open(member(z,BROAD+'inputs/external_test_registry_blinded.csv'))).set_index('ModelID').loc[ids]
        excluded=pd.read_csv(z.open(member(z,SANGER+'frozen_cohort/sanger_independent_cohort_excluded_14.csv')))
        prior=pd.read_csv(z.open(member(z,SANGER+'frozen_cohort/locked_target_panel_20.csv'))).gene_symbol
    expr=np.tile(fills,(len(ids),1))
    expr[:,index>=0]=x[:,index[index>=0]]
    expr=np.where(np.isfinite(expr),expr,fills)
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'queries.npz',expr=expr,genes=genes,ids=ids,tissue=tissues(registry),
                        known_overlap_sanger=excluded.sanger_ID.to_numpy(str),prior=prior.to_numpy(str))


def symbols(table):
    columns=[re.sub(r' \([0-9]+\)$','',str(g)) for g in table.columns]
    table.columns=columns
    return table.loc[:,~pd.Index(columns).duplicated(keep=False)]


def priors(source,org_dir,folder,passports):
    with np.load(folder/'queries.npz') as q, np.load(org_dir/'org_inputs.npz') as d:
        passport=pd.read_csv(passports).set_index('model_id').loc[d['ids']]
        overlaps=passport.model_name.isin(q['known_overlap_sanger']).to_numpy()
        org_ok=~d['held'] & ~np.isin(d['patient'],d['patient'][overlaps])
        genes=d['genes']
        reference=source/'depmap24q4'
        fits=pd.read_csv(reference/'Model.csv',keep_default_na=False).set_index('ModelID')
        donors=set(fits.reindex(q['ids']).PatientID.dropna())-{''}
        standard=fits.ModelType.eq('Cell Line') & fits.GrowthPattern.isin(['Adherent','Suspension'])
        fits=fits.loc[standard & ~fits.index.isin(q['ids']) & ~fits.PatientID.isin(donors)]
        def read_numeric(name):
            path=reference/name
            header=pd.read_csv(path,nrows=0).columns[1:]
            return symbols(pd.read_csv(path,index_col=0,dtype={col:'f4' for col in header}))
        y=read_numeric('CRISPRGeneEffect.csv')
        x=read_numeric('OmicsExpressionProteinCodingGenesTPMLogp1.csv')
        if x.index.has_duplicates or y.index.has_duplicates:raise ValueError('Ambiguous cell line')
        lines=sorted(set(fits.index)&set(x.index)&set(y.index))
        # Remove sublibrary columns with missing fitness or expression before selecting the common panel.
        g=[i for i,s in enumerate(genes) if s in x.columns and s in y.columns]
        sx=x.loc[lines,genes[g]].to_numpy();sy=y.loc[lines,genes[g]].to_numpy()
        finite=np.isfinite(sx).all(0)&np.isfinite(sy).all(0)
        g=np.asarray(g)[finite];sx=sx[:,finite];sy=sy[:,finite]
        if len(g)<10000 or len(lines)<400:raise ValueError('Unexpected reference coverage')
        raw_train=np.flatnonzero(org_ok[~d['held']])
        excluded=set(genes[d['panel']]) | set(q['prior'])
        eligible=np.array([s not in excluded for s in genes[g]])
        patient=fits.loc[lines,'PatientID'].to_numpy(str)
        patient=np.where(patient=='',lines,patient)
        np.savez_compressed(folder/'priors.npz',genes=genes[g],eligible=eligible,lx=sx,ly=sy,
                    lt=tissues(fits.loc[lines]),line_ids=np.array(lines),line_patients=patient,
                    ox=d['expr'][org_ok][:,g],oy=d['y'][raw_train][:,g],ot=d['tissue'][org_ok],
                    org_patients=d['patient'][org_ok], qx=q['expr'][:,g],qt=q['tissue'],ids=q['ids'])


def cell_folds(patients):
    order=sorted(set(patients),key=lambda s:hashlib.sha256(('assay-fold-1:'+s).encode()).hexdigest())
    mapping={s:i%4 for i,s in enumerate(order)}
    return np.array([mapping[s] for s in patients])


def experts(x,y,t,q,qt):
    predictions={f'ridge_{p}':v for p,v in ridge_rna(x,y,q,[.25,1.,4.]).items()}
    mean=y.mean(0)
    med=np.median(y,axis=0)
    predictions['mean']=np.broadcast_to(mean,(len(q),len(mean)))
    predictions['median']=np.broadcast_to(med,(len(q),len(med)))
    group={v:np.median(y[t==v],axis=0) for v in set(t)}
    predictions['tissue']=np.array([.5*med+.5*group.get(v,med) for v in qt])
    mu=x.mean(0)
    z=(x-mu)/np.maximum(x.std(0),.1)
    qs=(q-mu)/np.maximum(x.std(0),.1)
    near=np.argsort(-(qs@z.T)/np.maximum(np.linalg.norm(z,axis=1),.1),axis=1)[:,:15]
    predictions['neighbors']=y[near].mean(1)
    pred_local=np.sum((x-mu)*(y-mean),axis=0)/((len(x)+15)*x.var(0)+.01)
    predictions['own_rna']=mean+(q-mu)*pred_local
    return predictions


def select_source(x,y,t,patients,q,qt):
    folds=cell_folds(patients)
    held_errors={}
    # Retain only the summed scalar validation losses for the conventional cell lines.
    for i in range(4):
        train=folds!=i
        for method,pred in experts(x[train],y[train],t[train],x[~train],t[~train]).items():
            held_errors[method]=held_errors.get(method,0.)+float(np.abs(pred-y[~train]).sum(dtype=float))
    final=experts(x,y,t,q,qt)
    choice=min(held_errors,key=held_errors.get)
    final['selected']=final[choice]
    return final,choice


def predict(folder):
    with np.load(folder/'priors.npz') as d:
        lx,ly,lt,lp=(d[k] for k in ['lx','ly','lt','line_patients'])
        ox,oy,ot,op=(d[k] for k in ['ox','oy','ot','org_patients'])
        q,qt,genes,eligible,ids=(d[k] for k in ['qx','qt','genes','eligible','ids'])
    inputs=np.vstack([ox,q]);labels=np.r_[ot,qt];n=len(ox)
    broad,b_method=select_source(lx,ly,lt,lp,inputs,labels)
    o_method_bank,o_method=select_source(ox,oy,ot,op,q,qt)
    folds=cell_folds(op);org_oof=np.empty_like(oy)
    for i in range(4):
        keep=folds!=i
        org_oof[~keep]=experts(ox[keep],oy[keep],ot[keep],ox[~keep],ot[~keep])[o_method]
    # Stabilize gene weights by pooling genes with similar variation in the development cohort.
    line_source=broad['selected'][:n]
    raw=center_mix_weight(line_source,org_oof,oy)
    variability=np.median(np.abs(oy-np.median(oy,axis=0)),axis=0)
    strata=np.searchsorted(np.quantile(variability[eligible],[.25,.5,.75]),variability)
    a=line_source-line_source.mean(0);b=org_oof-org_oof.mean(0);y=oy-oy.mean(0)
    weights=raw.copy()
    for group in np.unique(strata):
        mask=strata==group;direction=b[:,mask]-a[:,mask]
        pooled=np.sum(direction*(y[:,mask]-a[:,mask]))/(np.sum(direction**2)+1e-8)
        weights[mask]=.25*raw[mask]+.75*np.clip(pooled,0,1)
    anchor=line_source.mean(0)
    line_delta=broad['selected'][n:]-anchor
    org_delta=o_method_bank['selected']-org_oof.mean(0)
    methods={**{'broad_'+k:v[n:] for k,v in broad.items()},**{'sanger_'+k:v for k,v in o_method_bank.items()}}
    methods['half_centered']=transport(anchor,line_delta,org_delta,.5)
    methods['sanger_centered']=anchor+org_delta
    methods['half_uncentered']=(broad['selected'][n:]+o_method_bank['selected'])/2
    methods['variance_weighted_transport']=transport(anchor,line_delta,org_delta,weights)
    if not all(np.isfinite(v).all() for v in methods.values()):raise ValueError('Nonfinite forecast')
    # Keep full query vectors for the primary and strongest components. Aggregate all competitors on the 94.
    native=[i for i,s in enumerate(ids) if s in {'ACH-002958','ACH-003040','ACH-003052'}]
    np.savez_compressed(folder/'forecast.npz',methods=np.array(list(methods)),genes=genes,eligible=eligible,
                    mean=np.stack([v[:94].mean(0) for v in methods.values()]),single=np.stack([v[native] for v in methods.values()]),
                    native=ids[native],mean_ids=ids[:94],weights=weights)
    record=dict(lines=len(lx),organoids=n,source_patients=len(set(op)),genes=len(genes),unseen_genes=int(eligible.sum()),
                broad_selected=b_method,sanger_selected=o_method,native=ids[native].tolist(),
                input_sha=hashlib.sha256((folder/'priors.npz').read_bytes()).hexdigest(),
                forecast_sha=hashlib.sha256((folder/'forecast.npz').read_bytes()).hexdigest())
    (folder/'assay_seal.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['queries','priors','predict']);ap.add_argument('folder',type=Path)
    ap.add_argument('--source',type=Path);ap.add_argument('--org',type=Path);ap.add_argument('--passports',type=Path)
    a=ap.parse_args()
    if a.action=='queries':queries(a.source,a.org,a.folder)
    elif a.action=='priors':priors(a.source,a.org,a.folder,a.passports)
    else:predict(a.folder)
