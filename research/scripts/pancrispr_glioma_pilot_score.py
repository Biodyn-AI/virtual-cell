"""Score the frozen glioma L200 forecasts on recipient-specific measured target panels."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from fresh_organoid_glioma_score import top_membership
from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import paired
from pancrispr_glioma_pilot_models import STUDY
from pancrispr_second_attribution import error_matrices,evaluate_assignment


def evaluate(y,bank,formats):
    methods={}
    by_patient={}
    for name,p in bank.items():
        if y.shape!=p.shape or not np.isfinite(p).all():
            raise ValueError('Invalid forecast shape or values')
        losses=np.nanmean(np.abs(y-p),axis=1)
        ranks=[]
        top=[]
        for observed,predicted in zip(y,p):
            mask=np.isfinite(observed)
            a,b=observed[mask],predicted[mask]
            if len(a)<2:
                raise ValueError('Insufficient donor target coverage')
            ranked=rankdata(b)
            ranks.append(np.corrcoef(rankdata(a),ranked)[0,1] if ranked.std()>0 else 0.)
            budget=min(100,len(a))
            top.append((top_membership(a,budget)@top_membership(b,budget))/budget)
        reference=bank['median'][0] if name=='severity' and 'median' in bank else None
        raw,normalized=error_matrices(y.astype(float),p.astype(float),reference)
        centered=weighted_correlation(y,p,np.repeat('GSC',len(y)),np.ones((1,len(y))))[0]
        methods[name]=dict(mae=float(losses.mean()),donor_mae=losses.tolist(),centered=float(centered),
                           donor_spearman=float(np.mean(ranks)),top100_recall=float(np.mean(top)),
                           donor_swaps={metric:evaluate_assignment(errors,formats) for metric,errors in [('raw',raw),('standardized',normalized)]})
        by_patient[name]=losses
    names=list(bank)
    alternatives=[n for n in names if n!='project']
    draws=np.random.default_rng(81572).integers(0,len(y),(10000,len(y)))
    best=min(alternatives,key=lambda n:methods[n]['mae'])
    result=dict(methods=methods,best=best,ranked=sorted(names,key=lambda n:methods[n]['mae']),
                strongest_reselected=paired(by_patient['project'],np.stack([by_patient[n] for n in alternatives]),draws),
                donors_better_than_best=int((by_patient['project']<by_patient[best]).sum()))
    published=[name for name in names if name.startswith('goloco')]
    if published:
        result['strongest_published']=paired(by_patient['project'],np.stack([by_patient[n] for n in published]),draws)
    return result


def score(root):
    folder=root/'analyses'/STUDY
    params=json.loads((folder/'forecast_seal.json').read_text())
    held=json.loads((folder/'held_receipt.json').read_text())
    if digest(folder/'held.npz')!=held['sha256'] or digest(folder/'forecast_seal.json')!=held['forecast_seal_sha256']:
        raise ValueError('Held outcomes or forecast lock do not match')
    panels={}
    with np.load(folder/'held.npz') as data:
        genes,ids,observed=(data[k] for k in ('genes','ids','observed'))
    for name,h in params['files'].items():
        file=folder/name
        if digest(file)!=h:
            raise ValueError('Frozen predictions have changed')
        with np.load(file) as predictions:
            np.testing.assert_array_equal(predictions['ids'],ids)
            target=observed[:,axis_map(genes,predictions['genes'])]
            report=evaluate(target,dict(zip(predictions['methods'],predictions['forecasts'])),predictions['formats'])
            panels[name]=dict(report,genes=target.shape[1],patients=ids.tolist(),observed=int(np.isfinite(target).sum()))
    (folder/'scores.json').write_text(json.dumps(panels,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    score(parser.parse_args().root)
