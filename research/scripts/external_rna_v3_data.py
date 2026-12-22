"""Prepare disjoint intervention and capture panels from Adamson GSE90546 metadata."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pandas as pd

from external_rna_v2 import model_predictions,sha
from external_rna_v2_data import FILE
from external_rna_v2_published import original

PREFIX="GSM2406681_10X010_"
CONTROL={"63(mod)_pBA580","Gal4-4(mod)_pBA582"}


def annotations(folder):
    with gzip.open(folder/(PREFIX+"barcodes.tsv.gz"),"rt") as f:cells=[l.strip() for l in f]
    with gzip.open(folder/(PREFIX+"genes.tsv.gz"),"rt") as f:features=list(csv.reader(f,delimiter="\t"))
    with gzip.open(folder/(PREFIX+"cell_identities.csv.gz"),"rt") as f:
        labels={}
        for row in csv.DictReader(f):
            if row["good coverage"]!="TRUE" or row["number of cells"]!="1":continue
            guide=row["guide identity"]
            if guide in CONTROL:t="control"
            elif guide.count("_")==1:t=guide.split("_")[0]
            else:continue
            if row["cell BC"] in labels:raise ValueError("Duplicate accepted barcode")
            labels[row["cell BC"]]=t
    return cells,features,labels


def historical_rows(root,targets,genes,reg):
    views={}
    for screen in ("source","K562_day6"):
        rows=[]
        with h5py.File(root/"source"/FILE[screen]) as f:
            lookup={g:i for i,g in enumerate(f["var/gene_id"].asstr()[:])}
            idx=[lookup[g] for g in genes]
            for n,t in enumerate(targets):
                groups=reg["files"][screen].get(t,[])
                if not groups and screen!="source":
                    rows.append(views["source"][n]);continue
                indexes,weights=zip(*groups)
                rows.append(np.average([f['X'][i][idx] for i in indexes],axis=0,weights=weights))
        views[screen]=np.array(rows)
    return views


def historical_bank(prior,targets,reg):
    with np.load(prior/"frozen/K562_day6_fit.npz") as fit:
        genes=fit["genes"].tolist();train_x=fit['x'];train_y=fit['y'];train_ids=fit['train_targets'].tolist()
    with np.load(prior/"development/source.npz") as f,np.load(prior/"development/K562_day6.npz") as o:
        source_cols={g:i for i,g in enumerate(f['genes'])};cols=[source_cols[g] for g in genes]
        valid=[t for t in o['targets'].tolist() if reg["splits"][t]=="validation"]
        historical=pd.DataFrame(f['effect'][:,cols],index=f['targets'],columns=genes)
        xval=f['effect'][[f['targets'].tolist().index(t) for t in valid]][:,cols]
        yval=o['effect'][[o['targets'].tolist().index(t) for t in valid]][:,cols]
    views=historical_rows(prior,targets,genes,reg)
    settings,pred=model_predictions(train_x,train_y,np.vstack([xval,views['source']]),yval)
    established=json.loads((prior/'frozen/seal.json').read_text())['forecasts']['K562_day6']['settings']
    if any(v["settings"]!=established[k]["settings"] for k,v in settings.items()):
        raise ValueError("K562 model settings changed")
    liu=original(prior/"source/liu_linear.py")
    new=[i for i,t in enumerate(targets) if t not in historical.index]
    if new:
        historical=pd.concat([historical,pd.DataFrame(views['source'][new],index=[targets[i] for i in new],columns=genes)])
    emb=liu.perturbation_embedding({"source":historical},"K562_day6",liu.K_PERT)
    gene_pc=liu.gene_embedding(train_y.T,genes,liu.K_PERT).to_numpy()
    coeff,mean=liu._solve_bilinear_ridge(train_y.T,gene_pc,emb.loc[train_ids].to_numpy().T,liu.RIDGE_ALPHA)
    liu_bilinear=(gene_pc@coeff@emb.loc[targets].to_numpy().T).T+mean
    return genes,views,pred,liu_bilinear


def register(folder,prior):
    reg=json.loads((prior/"registration.json").read_text())
    cells,features,labels=annotations(folder)
    available=set(cells); counts=Counter((int(c.rsplit("-",1)[1]),t) for c,t in labels.items() if c in available)
    groups=sorted({g for g,t in counts});candidates={t for g,t in counts if t!="control" and t in reg["files"]["source"]}
    eligible={t:[g for g in groups if counts[g,t]>=10 and counts[g,"control"]>=20] for t in candidates}
    targets=sorted(t for t,gg in eligible.items() if sum(g%2 for g in gg)>=3 and sum(g%2==0 for g in gg)>=3)
    order=sorted(targets,key=lambda t:hashlib.sha256(("RNA3-pilot-"+t).encode()).digest())
    pilot=sorted(order[:len(order)//3]);held=sorted(set(targets)-set(pilot))
    genes,views,pred,liu_bilinear=historical_bank(prior,targets,reg)
    symbols=dict((r[0],r[1]) for r in features); unique=Counter(r[0] for r in features)
    use=[i for i,g in enumerate(genes) if unique[g]==1 and symbols[g] not in set(labels.values()) and
         np.isfinite(views['source'][:,i]).all() and np.isfinite(views['K562_day6'][:,i]).all()]
    inputs=folder/"historical.npz"
    np.savez_compressed(inputs,genes=np.array(genes)[use],targets=targets,
                        raw=views['source'][:,use],day6=views['K562_day6'][:,use],
                        liu_bilinear=liu_bilinear[:,use],v2=pred['residual_transfer'][:,use],ridge=pred['linear_kernel_ridge'][:,use])
    receipt=dict(pilot=pilot,held=held,eligible={t:eligible[t] for t in targets},groups=groups,
                 input_sha256=sha(inputs),plan_sha256=sha(Path(__file__).resolve().parents[1]/'docs/external_rna_v3_plan.md'),
                 coverage={t:{str(g):counts[g,t] for g in groups} for t in [*targets,'control']},
                 historical_day6_matches=sum(t in reg["files"]["K562_day6"] for t in targets),genes=len(use))
    (folder/"registration.json").write_text(json.dumps(receipt,indent=2))
    return receipt


def phase(folder,phase):
    reg=json.loads((folder/"registration.json").read_text())
    if phase in ("held", "reference"):
        seal=json.loads((folder/'seal.json').read_text())
        if sha(folder/'forecasts.npz')!=seal["forecast_sha256"]:raise ValueError("Unsealed forecast")
    cells,features,labels=annotations(folder)
    rows=reg['held' if phase=='reference' else phase]
    groups=[g for g in reg['groups'] if g%2==(0 if phase=='held' else 1)]
    with np.load(folder/'historical.npz') as bank:genes=bank['genes'].tolist()
    gene_idx={g:i for i,g in enumerate(genes)}
    by_name={(g,t):i for i,(g,t) in enumerate((g,t) for g in groups for t in ['control',*rows])}
    m=[by_name.get((int(c.rsplit('-',1)[1]),labels.get(c)),-1) for c in cells]
    n=len(by_name);gmap=folder/'genes.map';cmap=folder/(phase+'-cells.map')
    np.savetxt(gmap,[gene_idx.get(g,-1) for g,s in features],fmt='%d')
    np.savetxt(cmap,m,fmt='%d')
    path=folder/(phase+'-moments.bin')
    subprocess.run([str(folder/'reader'),str(folder/'adamson_verified_matrix.gz'),str(gmap),str(cmap),str(n),str(path)],check=True)
    data=np.fromfile(path,dtype=np.float64);sizes=data[:n];sums,squares=data[n:].reshape(2,n,len(genes))
    effects=[]
    for t in rows:
        profiles=[]
        for g in groups:
            j,k=by_name[(g,t)],by_name[(g,'control')]
            if g not in reg['eligible'][t] or sizes[j]<10 or sizes[k]<20:continue
            ctrl=sums[k]/sizes[k]
            sd=np.sqrt(np.maximum(0,squares[k]/sizes[k]-ctrl**2))
            profiles.append(np.divide(sums[j]/sizes[j]-ctrl,sd,out=np.full(len(sd),np.nan),where=sd>0))
        if len(profiles)<3:raise ValueError("Insufficient captures in "+t)
        effects.append(np.mean(profiles,axis=0))
    np.savez_compressed(folder/(phase+'.npz'),genes=genes,targets=rows,observed=effects,
                        counts=sizes.reshape(len(groups),1+len(rows)),groups=groups)
    print(phase,len(rows),len(genes),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','pilot','held','reference'])
    p.add_argument('folder',type=Path);p.add_argument('prior',nargs='?',type=Path);a=p.parse_args()
    if a.action=='register':
        r=register(a.folder,a.prior);print(len(r['pilot']),len(r['held']),r['genes'],r['historical_day6_matches'])
    else:phase(a.folder,a.action)
