"""Freeze the original goloco forest on unseen Sanger patients with historical unit matching."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd
from fresh_organoid_sanger_ky import STUDY,records
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_forest_reader import ForestReader,predict_one
from pancrispr_landmark import authors_axis,group_folds
from pancrispr_glioma_pilot_models import quantile_transfer

SOURCE='2026-12-05-pancrispr-landmark'


def pilot_gene(symbol,aliases,pilot_ids):
    return bool(aliases.get(symbol,set())&pilot_ids)


def hash_panel(genes,n=384):
    return sorted(genes,key=lambda g:hashlib.sha256(('fresh-sanger-native-refit-v1/'+g).encode()).digest())[:n]


def prepare(root):
    study=root/'analyses'/STUDY;src=root/'source-archives'/SOURCE
    if (study/'forest_axis.npz').exists() or (study/'forecast_seal.json').exists():raise ValueError('Historical native design already frozen')
    with np.load(study/'inputs.npz') as b:
        genes=b['genes'];pilot=b['pilot'];x=b['train_x'];q=b['query'];fold=group_folds(b['development_tissue'])
    author=records(src/'L200_landmark_genes.csv');ids={row['feature'].split(' (')[0]:re.search(r'\((\d+)\)',row['feature'])[1] for row in author}
    pilot_ids=[ids[g] for g in pilot];all_pilot=set(ids.values())
    hist=src/'19q4_Achilles_gene_effect.csv';cols=pd.read_csv(hist,nrows=0).columns
    by_id={m[1]:k for k in cols if (m:=re.search(r'\((\d+)\)$',k))}
    # A missing native reference has no defensible unit transform. Every competitor uses the same remaining pilots.
    shared=np.array([p in by_id for p in pilot_ids]);missing_native=pilot[~shared].tolist()
    x=x[:,shared];q=q[:,shared];pilot=pilot[shared];pilot_ids=[ids[g] for g in pilot]
    selected=[cols[0],*[by_id[k] for k in pilot_ids]]
    raw=pd.read_csv(hist,usecols=selected).set_index(cols[0])
    history=set(raw.index);roster=json.loads((study/'roster_seal.json').read_text())
    if history.intersection({k for r in roster['primary'] for k in r['broad_family']+r['source19_aliases']}):raise ValueError('Held donor in native training')
    broad=raw[[by_id[p] for p in pilot_ids]].to_numpy()
    all_map=quantile_transfer(x,broad,np.vstack([x,q]));oof=np.empty_like(x)
    for k in np.unique(fold):oof[fold==k]=quantile_transfer(x[fold!=k],broad,x[fold==k])
    aliases=defaultdict(set);official=defaultdict(set)
    annotation=root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz'
    ann=pd.read_csv(annotation,sep='\t',usecols=['GeneID','Symbol','Synonyms'],dtype=str,keep_default_na=False)
    for row in ann.itertuples():
        official[row.Symbol].add(row.GeneID)
        for t in (row.Symbol,*row.Synonyms.split('|')):
            if t not in ('','-'):aliases[t].add(row.GeneID)
    for ident,label in by_id.items():aliases[label.rsplit(' (',1)[0]].add(ident)
    targets=np.array([g for g in genes if not pilot_gene(g,aliases,all_pilot)])
    identifiers={s.rsplit(' (',1)[0]:i for i,s in by_id.items()}
    for g in targets:
        if g not in identifiers and len(official[g] or aliases[g])==1:identifiers[g]=next(iter(official[g] or aliases[g]))
    known=np.array([g for g in targets if g in identifiers]);ents=np.array([identifiers[g] for g in known])
    # One target symbol per physical gene in the primary panel.
    dupes={v for v,n in zip(*np.unique(ents,return_counts=True)) if n>1}
    good=~np.isin(ents,list(dupes));known=known[good];ents=ents[good]
    ix,features=authors_axis(src,ents,known,pilot_ids,True);syms=known[ix];entrez=ents[ix]
    demo=pd.read_csv(src/'PC9SKMELCOLO_L200_CERES_Features.csv');labels=demo.feature.str.split(' (',regex=False).str[0].to_numpy()
    ref=demo.drop(columns='feature').to_numpy(float).T[:,axis_map(labels,pilot)]
    gold=pd.read_csv(src/'PC9SKMELCOLO_L200_CERES_Features_prediction.csv').set_index('gene')
    mask=np.isin(syms,gold.index);syms=syms[mask];entrez=entrez[mask];features=features[mask]
    golden=gold.loc[syms,[k+' (CERES Pred)' for k in demo.columns[1:]]].to_numpy(float).T
    dest=study/'forest_axis.npz'
    np.savez_compressed(dest,pilot=pilot,genes=syms,entrez=entrez,features=features,fixture=ref,golden=golden,query=np.vstack([oof,all_map]),safe_targets=targets,fold=fold)
    (study/'forest_axis.json').write_text(json.dumps(dict(sha256=digest(dest),masked_inputs_sha256=digest(study/'inputs.npz'),reference19_sha256=digest(hist),reference19_donors=len(history),
        missing_native_reference=missing_native,common_pilot=len(pilot),native_targets=len(syms),safe_targets=len(targets),excluded_possible_pilot_alias=sorted(set(genes)-set(targets)),duplicate_entrez=sorted(dupes)),indent=2)+'\n')
    print('Native candidate genes',len(syms),'whole safe gene set',len(targets),flush=True)


def native(root,shard,shards):
    study=root/'analyses'/STUDY;file=study/'forest_axis.npz';src=root/'source-archives'/SOURCE
    if digest(file)!=json.loads((study/'forest_axis.json').read_text())['sha256']:raise ValueError('Native design changed')
    if (study/'forecast_seal.json').exists():raise ValueError('The complete forecasts are already frozen')
    with np.load(file) as b:genes,features,fixture,golden,q=(b[k] for k in ['genes','features','fixture','golden','query'])
    take=np.arange(shard,len(genes),shards);pred=[];errors=[];trees=[];marker=b'X\x0b\x00\x00\x00estimators_'
    with zipfile.ZipFile(src/'ceres-infer.zip') as archive:
        for i in take:
            feat=features[i];feat=feat[feat>=0];raw=archive.read('ceres-infer/L200_models/model_rd10_'+genes[i]+'.pkl')
            predictions=predict_one(raw,np.vstack([fixture[:,feat],q[:,feat]]))
            header=raw.index(marker);forest=ForestReader(io.BytesIO(raw[:header]+b'ub.')).load()
            trees.append(forest.n_estimators);errors.append(float(np.max(np.abs(predictions[:3]-golden[:,i]))));pred.append(predictions[3:].astype('f4'))
    out=study/f'native_part_{shard}_{shards}.npz';np.savez_compressed(out,indices=take,pred=np.stack(pred).T,fixture_error=errors,trees=trees)
    print('Verified',len(take),'native forests in shard',shard,flush=True)


def combine(root,shards):
    study=root/'analyses'/STUDY;dest=study/'native_bank.npz'
    if dest.exists() or (study/'forecast_seal.json').exists():raise ValueError('Native bank has already frozen')
    with np.load(study/'forest_axis.npz') as b:genes=b['genes'];entrez=b['entrez'];n=len(b['query'])
    predictions=np.empty((n,len(genes)),dtype='f4');trees=np.zeros(len(genes),int);errors=np.full(len(genes),np.nan)
    for k in range(shards):
        with np.load(study/f'native_part_{k}_{shards}.npz') as b:
            ix=b['indices'];np.testing.assert_array_equal(ix,np.arange(k,len(genes),shards))
            predictions[:,ix]=b['pred'];trees[ix]=b['trees'];errors[ix]=b['fixture_error']
    accepted=errors<=2e-6
    if accepted.mean()<.99 or not np.isfinite(errors).all():raise ValueError('Native model fixtures are incomplete or differ')
    symbols=dict(zip(entrez[accepted],genes[accepted]));primary=[symbols[e] for e in hash_panel(list(symbols))]
    np.savez_compressed(dest,genes=genes[accepted],entrez=entrez[accepted],trees=trees[accepted],pred=predictions[:,accepted],primary=primary)
    receipt=dict(sha256=digest(dest),source_axis_sha256=digest(study/'forest_axis.npz'),genes=int(accepted.sum()),
                 primary=len(primary),max_retained_fixture_error=float(np.max(errors[accepted])),
                 rejected_fixture={g:float(e) for g,e in zip(genes[~accepted],errors[~accepted])})
    (study/'native_bank.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','native','combine']);p.add_argument('root',type=Path);p.add_argument('--shard',default=0,type=int);p.add_argument('--shards',default=1,type=int);args=p.parse_args()
    if args.stage=='prepare':prepare(args.root)
    elif args.stage=='native':native(args.root,args.shard,args.shards)
    else:combine(args.root,args.shards)
