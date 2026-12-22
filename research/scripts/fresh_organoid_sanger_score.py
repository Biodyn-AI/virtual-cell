"""Seal and score held Sanger knockout effects in their original corrected-log-fold-change units."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from scipy.stats import rankdata

STAGES=('primary','native','wide')
MEMBER='EssentialityMatrices/01_corrected_logFCs.tsv'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def seal(study, stages=STAGES):
    p=study/'forecast_seal.json'
    if p.exists() or (study/'held.npz').exists():raise ValueError('The numerical comparison is already sealed or opened')
    with np.load(study/'inputs.npz') as b:patients=b['patients'];ids=b['ids']
    with np.load(study/'native_bank.npz') as b:native=b['genes'];primary=b['primary']
    files={};coverage={}
    for stage in stages:
        file=study/f'forecast_{stage}.npz'
        with np.load(file) as b:
            np.testing.assert_array_equal(b['ids'],ids)
            if stage in ('primary','native'):np.testing.assert_array_equal(b['genes'],primary if stage=='primary' else native)
            if b['values'].shape!=(len(b['methods']),len(ids),len(b['genes'])) or not np.isfinite(b['values']).all():raise ValueError('Incomplete prediction bank')
            if stage!='wide' and not {'joint_pooled','joint_quartiles','local_refit','goloco_affine40'}<=set(b['methods']):raise ValueError('The matched forest comparison is missing')
            coverage[stage]=dict(genes=len(b['genes']),methods=b['methods'].tolist())
        files[file.name]=digest(file)
    for name in ['inputs.npz','native_bank.npz','forest_axis.npz','refit.npz']:files[name]=digest(study/name)
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),files=files,people=patients.tolist(),ids=ids.tolist(),panels=coverage,received_nonlandmark_values_opened=0)
    p.write_text(json.dumps(receipt,indent=2)+'\n')


def recover(study,archive):
    seal=json.loads((study/'forecast_seal.json').read_text())
    for name,want in seal['files'].items():
        if digest(study/name)!=want:raise ValueError('A registered source or forecast has changed')
    if digest(archive)!='52bc7a58e39cbe8b973a82868057431f4b645c325d4994d20f11531a875c9d46':raise ValueError('Incorrect Project Score source')
    with np.load(study/'forecast_wide.npz') as b:ids=b['ids'];genes=b['genes']
    wanted=set(genes);out={}
    with zipfile.ZipFile(archive) as z,z.open(MEMBER) as f:
        rows=csv.reader(io.TextIOWrapper(f),delimiter='\t');header=next(rows);columns=[header.index(c) for c in ids]
        for row in rows:
            gene=row[0]
            if gene in wanted:out[gene]=[float(row[j]) if row[j] not in ('NA','','NaN') else np.nan for j in columns]
    if set(out)!=wanted:raise ValueError('Held genes missing in the original physical assay')
    y=np.array([out[g] for g in genes]).T
    np.savez_compressed(study/'held.npz',genes=genes,ids=ids,fitness=y)


def measure(y,p,tissue):
    n=len(p);mae=np.nanmean(np.abs(y-p),axis=1)
    rho=[]
    for real,pred in zip(y,p):
        good=np.isfinite(real)
        rho.append(np.corrcoef(rankdata(real[good]),rankdata(pred[good]))[0,1] if np.ptp(pred[good]) else 0.)
    match=local_match=0.;comparisons=local_n=0
    for i in range(1,n):
        actual=np.sign(y[i]-y[:i]);pred=np.sign(p[i]-p[:i]);valid=np.isfinite(actual)&(actual!=0)
        correct=(actual==pred)+.5*(pred==0);related=tissue[:i]==tissue[i]
        match+=np.sum(correct,where=valid);comparisons+=int(valid.sum())
        local_match+=np.sum(correct,where=valid&related[:,None]);local_n+=int(valid[related].sum())
    return dict(mae=float(mae.mean()),donor_mae=mae.tolist(),equal_tissue_mae=float(np.mean([mae[tissue==t].mean() for t in np.unique(tissue)])),
                mean_rank=float(np.mean(rho)),donor_concordance=float(match/comparisons) if comparisons else None,
                within_tissue_concordance=float(local_match/local_n) if local_n else None)


def family_gain(losses,model):
    names=[k for k in losses if k!=model];proposed=np.array(losses[model]);others=np.array([losses[k] for k in names])
    best=int(np.argmin(others.mean(1)));delta=others-proposed
    rng=np.random.default_rng(20261205);gains=[]
    for _ in range(20):
        rows=rng.integers(len(proposed),size=(500,len(proposed)));gains.extend(np.min(delta[:,rows].mean(2),axis=0))
    return dict(strongest=names[best],gain=float(delta[best].mean()),bootstrap_95=np.quantile(gains,[.025,.975]).tolist(),n=int(len(proposed)),wins=int(np.count_nonzero(delta[best]>0)),
                leave_one_out_minimum_gain=float(np.min((delta.sum(1,keepdims=True)-delta)/(len(proposed)-1))))


def score(study,stage,unit='original Sanger CRISPRcleanR copy-number-corrected log2 fold change'):
    seal=json.loads((study/'forecast_seal.json').read_text());file=study/f'forecast_{stage}.npz'
    if digest(file)!=seal['files'][file.name]:raise ValueError('Frozen bank changed')
    with np.load(study/'inputs.npz') as ref:tissues=ref['tissues'];patients=ref['patients']
    with np.load(file) as b,np.load(study/'held.npz') as held:
        genes=b['genes'];ids=b['ids'];methods=b['methods'];values=b['values'];np.testing.assert_array_equal(held['ids'],ids)
        index={g:i for i,g in enumerate(held['genes'])};y=held['fitness'][:,[index[g] for g in genes]]
    metrics={name:measure(y,pred,tissues) for name,pred in zip(methods,values)}
    comparisons={m:family_gain({k:r['donor_mae'] for k,r in metrics.items()},m) for m in ['local_quartiles','joint_pooled','joint_quartiles'] if m in metrics}
    out=dict(panel=stage,score=unit,forecast_sha256=digest(file),held_sha256=digest(study/'held.npz'),
             genes=len(genes),measured_entries=int(np.isfinite(y).sum()),donors=patients.tolist(),tissues=tissues.tolist(),methods=metrics,comparisons=comparisons)
    (study/f'scores_{stage}.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['seal','recover',*STAGES]);p.add_argument('study',type=Path);p.add_argument('--archive',type=Path);args=p.parse_args()
    if args.stage=='seal':seal(args.study)
    elif args.stage=='recover':recover(args.study,args.archive)
    else:score(args.study,args.stage)
