"""Open the registered Yale 24 h endpoints only after verifying the full signed forecast."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import warnings

import numpy as np

from repeat_p21_probability109_issue import checked
from repeat_turnover_early_retention_yale import LINES, PLATFORMS, read_yale
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect


def panel(outcome, forecasts, names, draws=0):
    enrolled=len(outcome)
    measurable=np.isfinite(outcome).any(axis=1)
    target=outcome[measurable]; forecast=forecasts[measurable]
    measured=np.isfinite(target)
    counts=measured.sum(axis=0)
    if np.any(counts==0):raise ValueError('One line has no scored outcomes')
    losses=np.nan_to_num(abs(target[:,:,None]-forecast))
    line_mae=losses.sum(axis=0)/counts[:,None]
    pooled=line_mae.mean(axis=0)
    best=int(np.argmin(pooled[1:]))+1
    row=dict(enrolled=enrolled,line_genes=counts.tolist(),union=int(measurable.sum()),both=int(measured.all(axis=1).sum()),
             line_mae=dict(zip(names,line_mae.T.tolist())),pooled_mae=dict(zip(names,pooled.tolist())),
             rank=int(1+np.sum(pooled<pooled[0]-1e-12)),strongest=names[best],gain=float(pooled[best]-pooled[0]))
    if draws:
        rng=np.random.default_rng(20261214); sampled=[]
        # Preserve gene sharing across lines and each line's observed denominator.
        while sum(len(batch) for batch in sampled)<draws:
            w=rng.multinomial(len(target),np.full(len(target),1/len(target)),size=64)
            denominators=w@measured
            valid=(denominators>0).all(axis=1)
            if not valid.any():continue
            w=w[valid];denominators=denominators[valid]
            means=sum((w@losses[:,i,:])/denominators[:,i,None] for i in range(len(counts)))/len(counts)
            sampled.append(means[:,1:]-means[:,:1])
        gains=np.concatenate(sampled)[:draws]
        row['strongest_reselected_interval95']=np.quantile(gains.min(axis=1),[.025,.975]).tolist()
        row['gain_interval95']=dict(zip(names[1:],np.quantile(gains,[.025,.975],axis=0).T.tolist()))
        row['paired_gene_draws']=draws
    return row


def score(root,backup,repo):
    receipt=json.loads((root/'forecasts/issue.json').read_text())
    saved=Path(receipt['snapshot'])
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    verify_signed_receipt(saved,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    checked(saved/'data/release.sha256',receipt['release'])
    info=json.loads((saved/'data/forecast/details.json').read_text())
    checked(root/'forecasts/details.json',digest(saved/'data/forecast/details.json'))
    field=checked(root/'forecasts/field.npz',info['forecast'])
    checked(saved/'data/forecast/field.npz',info['forecast'])
    with np.load(field) as bank:
        genes,names,forecasts=bank['genes'],bank['methods'].tolist(),bank['values']
    aliases=json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']
    values,columns=read_yale(root,'held',genes,aliases)
    for platform in PLATFORMS:
        if columns[platform]['report']!=info['yale_early_columns'][platform]['report']:raise ValueError('Study source changed')
    measured=values[:,:,:,0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);target=np.nanmedian(measured,axis=2)
    raw=root/'held/measurement.npz'
    np.savez_compressed(raw,genes=genes,lines=np.array(LINES),platforms=np.array(PLATFORMS),measured=measured,by_line=target)
    with np.load(checked(root/'early/yale.npz',digest(saved/'data/early/yale.npz'))) as early:
        known=np.isfinite(early['values']).any(axis=2)
    summary=dict(physical_lines=list(LINES),platform_names=list(PLATFORMS),issue=receipt,forecast=info['forecast'],
                 chosen_weight=info['chosen_weight'],source=columns,measured=digest(raw),
                 equivalent_fixed_rate=f"rate_weight/{info['chosen_weight']}",primary=panel(target,forecasts,names,4096),
                 both_early_clocks=panel(np.where(known.all(axis=2),target,np.nan),forecasts,names,4096),
                 platforms={name:panel(measured[:,:,i],forecasts,names) for i,name in enumerate(PLATFORMS)})
    outputs=root/'held/scores.json'
    outputs.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    artifact=repo/'results/repeat_turnover_early_retention_yale.json.gz'
    artifact.write_bytes(gzip.compress(outputs.read_bytes(),compresslevel=9,mtime=0))
    files={'issue/receipt.json':root/'forecasts/issue.json','held/measurement.npz':raw,'held/scores.json':outputs,
           'repo/result.json.gz':artifact,'repo/scorer.py':Path(__file__),'repo/test.py':repo/'tests/test_repeat_turnover_early_retention_yale_score.py'}
    for p in (root/'source').glob('*Fibroblast*.tsv'):files['source/'+p.name]=p
    evidence=protect(root,backup,'early_retention_yale_result',files)
    recovery=repo/'results/repeat_turnover_early_retention_yale_recovery.json'
    recovery.write_text(json.dumps(evidence,indent=2)+'\n')
    (root/'held/result_recovery.json').write_bytes(recovery.read_bytes())
    print(summary['primary']['rank'],summary['primary']['strongest'],summary['primary']['gain'],flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('backup',type=Path);parser.add_argument('repo',type=Path)
    args=parser.parse_args();score(args.root,args.backup,args.repo)
