"""Recompute locked patient-level CRISPR metrics from named predictions and the official JSON blocks."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from pancrispr_independent import archive_hash, official_matrix


def center_columns(truth,prediction,groups):
    pairwise=[]
    observed=np.isfinite(truth)
    for group in np.unique(groups):
        keep=np.asarray(groups)==group
        actual=truth[keep];estimate=prediction[keep];mask=observed[keep];n=mask.sum(0)
        # A singleton observation for a gene in a tissue has no within-tissue variation.
        valid=mask&(n>=2)
        mean_true=np.nansum(actual,axis=0)/np.maximum(n,1)
        mean_pred=np.where(mask,estimate,0.).sum(0)/np.maximum(n,1)
        pairwise.append(((actual-mean_true)[valid],(estimate-mean_pred)[valid]))
    if not pairwise:return 0.
    x=np.concatenate([a for a,_ in pairwise]);y=np.concatenate([b for _,b in pairwise])
    denom=np.sqrt(np.dot(x,x)*np.dot(y,y))
    return float(np.dot(x,y)/denom) if denom>1e-8 else 0.


def per_method(truth,predictions,tissues,budget=100):
    truth=np.asarray(truth,dtype='f8');predictions=np.asarray(predictions,dtype='f8')
    if truth.shape!=predictions.shape or not np.isfinite(predictions).all():raise ValueError('Forecast shape or values invalid')
    losses=[];ranks=[];hits=[];depleted=[]
    for actual,estimate in zip(truth,predictions):
        mask=np.isfinite(actual);y=actual[mask];p=estimate[mask]
        if len(y)<budget:raise ValueError('Insufficient observed genes in a donor')
        losses.append(np.abs(y-p).mean())
        ranks.append(float(np.corrcoef(rankdata(y),rankdata(p))[0,1]) if np.ptp(p)>0 and np.ptp(y)>0 else 0.)
        left=np.argsort(y,kind='stable')[:budget];right=np.argsort(p,kind='stable')[:budget]
        hits.append(len(set(left)&set(right)));depleted.append(int((y[right]<-.5).sum()))
    return (dict(mean_patient_mae=float(np.mean(losses)),gene_centered_pearson=center_columns(truth,predictions,np.zeros(len(truth))),
                 tissue_gene_centered_pearson=center_columns(truth,predictions,tissues),mean_patient_spearman=float(np.mean(ranks)) if ranks else None,
                 ranked_donors=len(ranks),mean_overlap=float(np.mean(hits)),sum_overlap=int(sum(hits)),sum_depleted=int(sum(depleted)),top_budget=budget),np.asarray(losses))


def best_gap(losses,candidate,competitors,draws):
    ref=losses[candidate];bank=np.stack([losses[k] for k in competitors]);mean_loss=bank.mean(1)
    per_draw=np.min(np.stack([v[draws].mean(1) for v in bank]),axis=0)-ref[draws].mean(1)
    return dict(candidate=candidate,point=float(mean_loss.min()-ref.mean()),best_reference=competitors[np.argmin(mean_loss)],
                interval=np.quantile(per_draw,[.025,.975]).tolist(),fraction_positive=float((per_draw>0).mean()))


def replay(root,study_name,bank_path,blocks,output,candidates,draws_n=10000,seed=81572):
    primary=root/'analyses'/study_name
    for cohort in ('2026-12-05-pancrispr-landmark','2026-12-05-pancrispr-second'):
        folder=root/'analyses'/cohort
        if not (folder/'global_seal.json').exists():raise RuntimeError('Both cohorts must be frozen before opening nonlandmark outcomes')
    reference=json.loads((primary/'global_seal.json').read_text())
    if archive_hash(bank_path)!=reference['forecast_sha256']:raise ValueError('Forecast checksum differs from the frozen registry')
    # Every screen is associated with exactly one patient in the cohort.
    with np.load(root/'analyses'/study_name/'inputs.npz') as source:
        screens,patient,tissue=source['ids'],source['patients'],source['tissues']
    if len(set(patient))!=len(screens):raise ValueError('Donor count differs from screen count')
    with np.load(bank_path) as bank:
        genes=bank['genes'];names=bank['methods'].tolist();budgets=bank['budgets'].tolist();pred=bank['forecasts'];np.testing.assert_array_equal(screens,bank['ids'])
    truth,observed=official_matrix(blocks,screens,genes)
    methods={};losses={}
    for i,name in enumerate(names):
        methods[name],losses[name]=per_method(truth,pred[i],tissue)
        methods[name]['patient_mae']=losses[name].tolist()
    draws=np.random.default_rng(seed).integers(0,len(screens),(draws_n,len(screens)))
    best={}
    for candidate in candidates:
        references=[name for name,budget in zip(names,budgets) if name!=candidate and (candidate!=reference['primary'] or budget=='historical')]
        best[candidate]=best_gap(losses,candidate,references,draws)
        best[candidate]['vs_modern_refit']=best_gap(losses,candidate,['refit_published_RF'],draws)
        best[candidate]['tissue_macro_mae']={method:float(np.mean([losses[method][tissue==group].mean() for group in np.unique(tissue)])) for method in [candidate]+references}
        best[candidate]['per_tissue']={}
        for group in sorted(set(tissue)):
            keep=tissue==group
            def sensitivity(which):
                best_name=min(references,key=lambda name:losses[name][which].mean())
                return dict(donors=int(which.sum()),best_reference=best_name,gap=float(losses[best_name][which].mean()-losses[candidate][which].mean()))
            best[candidate]['per_tissue'][group]=dict(here=sensitivity(keep),excluding=sensitivity(~keep))
    report=dict(utc=datetime.now(timezone.utc).isoformat(),cohort=study_name,patients=len(patient),genes=len(genes),observed=int(observed.sum()),
                prediction_bank_sha256=archive_hash(bank_path),official_manifest_sha256=archive_hash(blocks/'requests.json'),global_seal_sha256=archive_hash(primary/'global_seal.json'),
                methods=methods,paired=best,reselected_in_each_draw=True,bootstrap_seed=seed,bootstrap_n=draws_n)
    canonical=primary/'scores.json'
    if canonical.exists():report['canonical_reproduction']=compare(report,json.loads(canonical.read_text()))
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(study_name,len(methods),sorted((v['mean_patient_mae'],k) for k,v in methods.items())[:5])


def compare(audit,official):
    if set(audit['methods'])!=set(official['methods']):raise ValueError('Different methods in replay')
    if audit['observed']!=official['measured']:raise ValueError('Different number of held assay observations')
    columns={'mean_patient_mae':'mae','mean_patient_spearman':'mean_donor_spearman','sum_overlap':'top100_matches','sum_depleted':'top100_depleted',
             'gene_centered_pearson':'centered','tissue_gene_centered_pearson':'within_tissue','patient_mae':'by_donor'}
    differences={a:max(float(np.max(np.abs(np.asarray(m[a])-official['methods'][n][b]))) for n,m in audit['methods'].items()) for a,b in columns.items()}
    for budget,record in official['comparisons'].items():
        local=audit['paired'][record['candidate']]
        if record['best']!=local['best_reference']:raise ValueError(f'Best challenger changed on {budget}')
        for label,field in [('gain','point'),('ci95','interval')]:
            differences[budget+'_'+label]=float(np.max(np.abs(np.asarray(local[field])-record['paired_gain'][label])))
            differences[budget+'_vs_refit_'+label]=float(np.max(np.abs(np.asarray(local['vs_modern_refit'][field])-record['vs_published_RF'][label])))
        macro=record['macro_tissue_mae'];differences[budget+'_macro_tissue_mae']=max(abs(v-macro[n]) for n,v in local['tissue_macro_mae'].items())
        differences[budget+'_tissue_loo_gain']=max(abs(v['excluding']['gap']-record['leave_one_tissue_out'][n]['gain']) for n,v in local['per_tissue'].items())
    return dict(max_absolute_difference_by_metric=differences,agreement=all(v<(2e-5 if k in ('gene_centered_pearson','tissue_gene_centered_pearson') else 1e-9) for k,v in differences.items()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('study');p.add_argument('bank',type=Path);p.add_argument('blocks',type=Path);p.add_argument('output',type=Path);p.add_argument('--candidate',action='append',required=True)
    opt=p.parse_args();replay(opt.root,opt.study,opt.bank,opt.blocks,opt.output,opt.candidate)
