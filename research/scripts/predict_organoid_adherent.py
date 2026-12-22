"""Predict adherent-organoid knockout fitness from basal TPM and tissue."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from fitness_transfer_v2_inputs import enzyme_supply
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_organoid_recipient_calibration import predict as predict_registered


STUDY='2026-12-05-organoid-adherent-transfer'
FIT='2026-12-05-organoid-recipient-current36'
SOURCE='2026-11-30-fitness-transfer'
WEIGHTS=(0.,.25,.5,.75,1.)


def format_forecast(registered,center,conventional,weight):
    if weight not in WEIGHTS:raise ValueError('Use one of the five frozen deviation weights')
    return (conventional+weight*(registered-center)).astype('f4')


def query_rna(query,required,allowed_missing,fill):
    names=pd.Index(np.asarray(query['genes']).astype(str))
    tpm=np.atleast_2d(query['tpm'])
    if tpm.ndim!=2 or len(tpm)==0 or not names.is_unique or len(names)!=tpm.shape[1]:raise ValueError('Missing or duplicated RNA column label')
    order=names.get_indexer(required)
    if np.any((order<0)&~allowed_missing):
        raise ValueError('Missing required measured RNA '+', '.join(np.asarray(required)[(order<0)&~allowed_missing][:5]))
    observed=order>=0
    aligned=np.broadcast_to(fill,(len(tpm),len(required))).copy().astype(float)
    aligned[:,observed]=tpm[:,order[observed]]
    if not np.isfinite(aligned).all() or np.any(aligned<0):raise ValueError('Provide nonnegative finite unlogged TPM')
    return aligned,np.asarray(required)[~observed].tolist()


def export(root):
    studies=root/'analyses';d=studies/STUDY;fit=studies/FIT
    iso=json.loads((d/'isozyme_seal.json').read_text())
    project=json.loads((d/'project_seal.json').read_text())
    qinfo=json.loads((d/'query.json').read_text())
    base=json.loads((fit/'portable_model.json').read_text())
    source=root/'source-archives/2026-12-05-broad-nextgen-index/control_433_gene_mean.npz'
    human=studies/SOURCE/'human2.xml'
    hashes={source:json.loads(source.with_suffix('.receipt.json').read_text())['sha256'],
            human:iso['source_sha256'],fit/'all/anchor_forecast.npz':iso['training_anchor_sha256'],
            fit/'portable_anchor.npz':base['portable_anchor_sha256'],fit/'portable_model.npz':base['model_sha256'],
            d/'isozyme_forecasts.npz':iso['sha256'],d/'project_forecasts.npz':iso['project_sha256']}
    if iso['project_sha256']!=project['sha256']:raise ValueError('Incompatible frozen forecast references')
    if any(digest(k)!=v for k,v in hashes.items()):raise ValueError('A source or forecast differs from its seal')
    with np.load(fit/'portable_model.npz') as b:
        genes=b['genes'];rna=b['rna_genes'];x=b['expression'].astype(float);y=b['outcomes']
    allow=np.isin(rna,qinfo['unmapped']);measured=~allow
    with np.load(fit/'portable_anchor.npz') as b:
        if not np.array_equal(b['genes'],genes):raise ValueError('Incompatible base gene axes')
        center=b['center'];dome_anchor=b['anchor_433'];dome_weight=b['weight_433']
    with np.load(source) as b:reference=b['mean'][axis_map(b['symbol'],genes)]
    with np.load(studies/'2026-11-30-organoid-fitness/org_inputs.npz') as b:
        median=np.median(b['expr'][~b['held']][:,axis_map(b['genes'],rna)],axis=0).astype(float)
        # Match the raw-TPM transformation of the published 26Q3 query preparation.
        fill=np.exp2(median)-1
    with np.load(d/'isozyme_forecasts.npz') as b:target=b['genes']
    amounts=np.exp2(x[:,measured])-1
    shares,eligible=enzyme_supply(ET.parse(human).getroot(),rna[measured],amounts)
    if not np.array_equal(target,genes[np.isin(genes,rna[measured][eligible])]):
        raise ValueError('Human2 reaction rules produce a different set of eligible knockout targets')
    ix=axis_map(rna[measured],target);jx=axis_map(genes,target)
    with np.load(fit/'all/anchor_forecast.npz') as b:
        if not np.array_equal(b['genes'],genes):raise ValueError('Different deviation gene axes')
        mask=np.isfinite(y[:,jx]-.5*b['training_deviations'][:,jx])
    # The original regressions centered each RNA feature on donors measured for that specific knockout.
    features=np.stack([np.log2(1+amounts[:,ix]),shares[:,ix]])
    feature_centers=np.nanmean(np.where(mask,features,np.nan),axis=1)
    w=iso['coefficients']['own_RNA_and_Human2']
    if not np.isfinite(feature_centers).all() or len(w)!=2:raise ValueError('Unusable Human2 parameters')
    dest=d/'portable_parameters.npz'
    np.savez_compressed(dest,genes=genes,rna_genes=rna,allow_missing=allow,fill_tpm=fill,
                        conventional_mean=reference,registered_center=center,dome_anchor=dome_anchor,dome_weight=dome_weight,human_genes=target,
                        human_input_index=ix,human_target_index=jx,human_centers=feature_centers,human_weights=w)
    receipt=dict(model_sha256=digest(dest),base_receipt_sha256=digest(fit/'portable_model.json'),
                 human2_xml_sha256=digest(human),source_forecasts=dict(project=project['sha256'],human2=iso['sha256']),
                 control_sha256=hashes[source],genes=len(genes),human2_targets=len(target),
                 raw_tpm_features=len(rna),allowed_missing_rna=rna[allow].tolist(),human2_registration_weight=.5,
                 human2_coefficients=w,anchored_433_weight=float(dome_weight))
    (d/'portable_parameters.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


def parts(root,query,human2):
    studies=root/'analyses';d=studies/STUDY;fit=studies/FIT
    receipt=json.loads((d/'portable_parameters.json').read_text())
    path=d/'portable_parameters.npz'
    if digest(path)!=receipt['model_sha256'] or digest(fit/'portable_model.json')!=receipt['base_receipt_sha256']:
        raise ValueError('Portable parameter package differs from the frozen fit')
    with np.load(path) as b:
        rna=b['rna_genes'];allow=b['allow_missing']
        tpm,missing=query_rna(query,rna,allow,b['fill_tpm'])
        tissue=np.asarray(query['tissues'],dtype=str)
        if tissue.shape!=(len(tpm),):raise ValueError('Provide one tissue label per sample')
        genes,registered=predict_registered(studies,fit,dict(genes=rna,tpm=tpm,tissues=tissue))
        if not np.array_equal(genes,b['genes']):raise ValueError('Registered and conventional gene orders differ')
        delta=None;jx=b['human_target_index'];center=b['registered_center'];reference=b['conventional_mean']
        if human2:
            human=studies/SOURCE/'human2.xml'
            if digest(human)!=receipt['human2_xml_sha256']:raise ValueError('Human2 reference differs')
            measured=tpm[:,~allow];ix=b['human_input_index']
            shares,_=enzyme_supply(ET.parse(human).getroot(),rna[~allow],measured)
            f=np.stack([np.log2(1+measured[:,ix]),shares[:,ix]])
            delta=-np.einsum('f,fig->ig',b['human_weights'],f-b['human_centers'][:,None,:])
    return genes,registered,center,reference,jx,delta,missing


def apply(prepared,weight):
    genes,registered,center,reference,jx,delta,missing=prepared
    prediction=format_forecast(registered,center,reference,weight)
    if delta is not None:prediction[:,jx]=prediction[:,jx]+delta
    return genes,prediction,jx,missing


def anchored(root,prepared):
    genes,registered,center,_,jx,_,missing=prepared
    with np.load(root/'analyses'/STUDY/'portable_parameters.npz') as b:
        estimate=(b['dome_anchor']+b['dome_weight']*(registered-center)).astype('f4')
    return genes,estimate,jx,missing


def predict(root,query,weight=None,human2=False,mode='format'):
    if mode=='anchored_433':
        if human2 or weight is not None:raise ValueError('The anchored_433 method has its own fixed deviation coefficient')
        return anchored(root,parts(root,query,False))
    if mode!='format':raise ValueError('Unexpected adherent predictor mode')
    return apply(parts(root,query,human2),.5 if weight is None else weight)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest='operation',required=True)
    pack=sub.add_parser('export');pack.add_argument('root',type=Path)
    p=sub.add_parser('predict');p.add_argument('root',type=Path);p.add_argument('query',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=['format','anchored_433'],default='format')
    p.add_argument('--weight',type=float,choices=WEIGHTS,help='Format mode coefficient, default 0.5.')
    p.add_argument('--human2',action='store_true',help='Apply the frozen two-feature Human2 correction.')
    args=a.parse_args()
    if args.operation=='export':export(args.root)
    else:
        with np.load(args.query) as q:
            genes,fitness,jx,missing=predict(args.root,q,args.weight,args.human2,args.mode)
            ids=q['ids'] if 'ids' in q else np.arange(len(fitness)).astype(str)
            if ids.shape!=(len(fitness),) or len(set(ids))!=len(fitness):raise ValueError('Supply one unique ID per RNA sample')
        weight=.5 if args.weight is None else args.weight
        if args.mode=='anchored_433':
            receipt=json.loads((args.root/'analyses'/STUDY/'portable_parameters.json').read_text())
            weight=receipt['anchored_433_weight']
        np.savez_compressed(args.output,ids=ids,genes=genes,fitness=fitness,mode=args.mode,weight=weight,human2=args.human2,
                            human2_genes=genes[jx] if args.human2 else np.array([],dtype=str),imputed_rna=np.array(missing,dtype=str))
