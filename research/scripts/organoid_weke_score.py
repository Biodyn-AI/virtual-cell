"""Freeze historical-only WEKE calibrations, then score three previously held organoid cohorts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from organoid_adherent_score import verify_forecasts
from organoid_fitness_score import patient_means
from organoid_recipient_calibration import center_slope, read_outcome_rows
from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map


CURRENT = '2026-12-05-organoid-recipient-current36'
ADHERENT = '2026-12-05-organoid-adherent-transfer'
SANGER = '2026-11-30-organoid-fitness'
TRAIN = '2026-12-05-broad-nextgen-index/organoid_94_gene_effect.npz'


def calibrated(query, rows, donors, units, observed):
    historical = patient_means(query[rows], donors, units)
    return dict(raw=query, offset=query + np.nanmedian(observed-historical, axis=0),
                affine40=center_slope(historical, observed, query, 40))


def freeze(root, study):
    native = study/'native/native-forecasts.npz'
    train = root/'analyses'/CURRENT/'training.npz'
    native_sha = json.loads((native.parent/'native-seal.json').read_text())['forecasts_sha256']
    spec = json.loads(train.with_suffix('.json').read_text())
    if native_sha != digest(native) or spec['train_sha256'] != digest(train):
        raise ValueError('Native or historical calibration input changed')
    seal_path=study/'forecast-seal.json'
    if seal_path.is_file():
        prior=json.loads(seal_path.read_text())
        if (prior['native_sha256'],prior['training_sha256'],prior['forecast_sha256'])!=(native_sha,spec['train_sha256'],digest(study/'forecasts.npz')):
            raise ValueError('A previously frozen calibrated WEKE archive or its sources changed')
        return
    with np.load(native) as a, np.load(train) as b:
        ids = a['ids']; genes = a['genes']; held = b['held_models']; cal = b['cal_models']
        groups = b['groups'][axis_map(b['ids'], cal)]; units = np.asarray(spec['calibration_units'])
        if set(held) & set(cal) or set(groups) != set(units) or len(units) != 36:
            raise ValueError('Historical-only calibration split differs')
        np.testing.assert_array_equal(b['units'][:len(units)], units)
        rows = axis_map(ids, ['broad/'+i for i in cal])
        y = b['train_y'][:,axis_map(b['genes'], genes)]
        banks = {f'{ref}_{end}':a[ref+field] * sign for ref in ('original','donor_clean')
                 for end,field,sign in [('negative_probability','_p',-1),('gene_effect','_effect',1)]}
        complete = np.logical_and.reduce([np.isfinite(v).all(axis=0) for v in banks.values()])
        if not complete.any() or not np.isfinite(y[:,complete]).any(axis=0).all():
            raise ValueError('No common finite forecast genes, or historical outcomes unavailable')
        with np.load(root/'analyses'/ADHERENT/'shared_forecasts.npz') as old:
            shared = complete & np.isin(genes,old['genes'])
        adherent = np.flatnonzero([i.startswith('adherent/') for i in ids])
        forecasts = {}; shared_affine = {}
        for base,q in banks.items():
            for scaling,pred in calibrated(q[:,complete], rows, groups, units, y[:,complete]).items():
                forecasts[base+'_'+scaling] = pred.astype('f4')
            # The prior shared TrPLet affine fit pools its common slope only over the
            # shared panel. Match that historical information for each WEKE affine fit.
            historical_shared = patient_means(q[rows][:,shared],groups,units)
            shared_affine[base+'_affine40'] = center_slope(historical_shared,y[:,shared],q[adherent][:,shared],40).astype('f4')
    file = study/'forecasts.npz'
    np.savez_compressed(file, ids=ids, genes=genes[complete], methods=list(forecasts), forecasts=np.stack(list(forecasts.values())),
                        shared_genes=genes[shared], shared_ids=ids[adherent], shared_methods=list(shared_affine),
                        shared_forecasts=np.stack(list(shared_affine.values())))
    seal = dict(utc=datetime.now(timezone.utc).isoformat(), forecast_sha256=digest(file), native_sha256=native_sha,
                training_sha256=digest(train), available=int(len(genes)), common_complete=int(complete.sum()),
                calibration_patients=units.tolist(), methods=list(forecasts), excluded_for_nonfinite=genes[~complete].tolist())
    (study/'forecast-seal.json').write_text(json.dumps(seal, indent=2)+'\n')


def paired(anchor, rivals, draws):
    # Re-select the lowest-error competitor for the observed sample and each donor bootstrap.
    rivals = np.atleast_2d(rivals)
    samples = rivals[:,draws].mean(axis=2).min(axis=0) - anchor[draws].mean(axis=1)
    return dict(gain=float(rivals.mean(axis=1).min()-anchor.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())


def evaluate(actual, methods, units, tissues, anchor):
    observed = np.isfinite(actual)
    if len(set(units)) != len(units) or np.any(observed.sum(axis=1)==0):
        raise ValueError('Held patients must be distinct and have observations')
    rng = np.random.default_rng(21286516)
    draws = rng.integers(0,len(units),(5000,len(units)))
    metrics = {}; errors = {}
    for name,p in methods.items():
        if p.shape != actual.shape or not np.isfinite(p).all():
            raise ValueError('Mismatched or nonfinite predictions: '+name)
        p = p.astype(float)
        e = np.nanmean(abs(p-actual),axis=1); errors[name] = e
        weights = np.ones((1,len(units)))
        metrics[name] = dict(mae=float(e.mean()), per_patient_mae=e.tolist(),
                             within_tissue=float(weighted_correlation(actual,p,tissues,weights)[0]),
                             specificity=float(weighted_correlation(actual,p,np.zeros(len(units)),weights)[0]))
    comparisons = {}
    for name,e in errors.items():
        if name != anchor:
            comparisons[name] = dict(**paired(errors[anchor], e, draws), donors_anchor_better=int(sum(e>errors[anchor])),
                                     donors_competitor_better=int(sum(e<errors[anchor])))
    weke = [k for k in errors if k.startswith(('original_', 'donor_clean_'))]
    best = min(weke, key=lambda k:errors[k].mean())
    return dict(patients=list(map(str,units)), tissues=list(map(str,tissues)), genes=actual.shape[1], measured=int(observed.sum()),
                observed_per_patient=observed.sum(axis=1).tolist(), methods=metrics, anchor=anchor,
                paired_anchor_gains=comparisons, best_weke=best,
                gain_against_reselected_best_weke=paired(errors[anchor], np.stack([errors[k] for k in weke]), draws))


def native_audit(root, study):
    """Describe the authors' probability scale and documented reference-neighbor exposure."""
    with np.load(study/'native/native-forecasts.npz') as native:
        ids = native['ids']; original = native['original_ids']; clean = native['donor_clean_ids']
        p = native['original_p']; p_clean = native['donor_clean_p']
    meta = root/'source-archives/2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json'
    registry = json.loads(meta.read_text())['PatientID']
    overlap = json.loads((study/'query-overlap.json').read_text())
    blocked = np.array(overlap['blocked_reference_models'])
    roster = pd.read_csv(root/'analyses'/ADHERENT/'roster.csv')
    primary = set('adherent/'+m for m in roster.loc[roster.primary,'ModelID'])
    spec = json.loads((root/'analyses'/CURRENT/'training.json').read_text())
    calibration = set('broad/'+m for m in spec['calibration_models'])
    stable = set('broad/'+m for m in spec['held_models'] if m != 'ACH-003330')
    sets = dict(adherent=[i in primary for i in ids], broad_dome=[i in stable for i in ids],
                broad_calibration=[i in calibration for i in ids], sanger=[i.startswith('sanger/') for i in ids])
    audit = {}
    for cohort,mask in sets.items():
        labels = ids[mask]
        hits = np.isin(original[mask],blocked)
        self_hits = []
        for label,neighbors in zip(labels,original[mask]):
            patient = overlap['cohort_patients'][label]
            self_hits.append(sum(registry.get(n) == patient or n == label.split('/')[1] for n in neighbors))
        exposure = dict(models_with_blocked_neighbor=int(hits.any(1).sum()), blocked_neighbor_slots=int(hits.sum()),
                        clean_blocked_slots=int(np.isin(clean[mask],blocked).sum()))
        if cohort != 'sanger':
            exposure.update(models_with_own_model_or_patient=int(np.count_nonzero(self_hits)), own_patient_slots=int(sum(self_hits)))
        else:
            exposure['sanger_patients_with_known_cross_resource_link']=overlap['sanger_donors_with_link']
            exposure['sanger_patients_checked']=overlap['sanger_donors']
        audit[cohort]=dict(models=len(labels), exposure=exposure,
                           original_native_p_quantiles=np.nanquantile(p[mask],[0,.25,.5,.75,1]).tolist(),
                           clean_native_p_quantiles=np.nanquantile(p_clean[mask],[0,.25,.5,.75,1]).tolist())
    return audit


def score(root, study, mixture=False):
    seal=json.loads((study/'forecast-seal.json').read_text())
    if digest(study/'forecasts.npz') != seal['forecast_sha256']:
        raise ValueError('WEKE predictions differ from their numerical freeze')
    with np.load(study/'forecasts.npz') as z:
        ids=z['ids']; genes=z['genes']; names=z['methods']; weke=z['forecasts']
        shared_ids=z['shared_ids']; shared_genes=z['shared_genes']; shared_methods=z['shared_methods']; shared_affine=z['shared_forecasts']
    def weke_rows(cohort, models, targets):
        row=axis_map(ids, [cohort+'/'+m for m in models]); col=axis_map(genes,targets)
        return {name:x[np.ix_(row,col)] for name,x in zip(names,weke)}

    def measure(panel, actual, methods, units, labels, anchor, targets):
        if not mixture:
            return evaluate(actual,methods,units,labels,anchor)
        path=study/'mixture'/(panel+'.npz')
        receipt=json.loads((study/'mixture/seal.json').read_text())
        if receipt['source_forecast_sha256']!=seal['forecast_sha256'] or digest(path)!=receipt['files'][path.name]:
            raise ValueError('Frozen deviation mixture changed')
        with np.load(path) as b:
            r=axis_map(b['ids'],units); g=axis_map(b['genes'],targets)
            predictors={name:x[np.ix_(r,g)] for name,x in zip(b['methods'],b['forecasts'])}
        np.testing.assert_allclose(predictors['anchored_433'],methods[anchor],atol=2e-7,rtol=0)
        np.testing.assert_allclose(predictors['donor_clean_gene_effect_affine40'],methods['donor_clean_gene_effect_affine40'],atol=2e-7,rtol=0)
        report=evaluate(actual,predictors,units,labels,'equal_deviation_mixture')
        loss={k:np.asarray(v['per_patient_mae']) for k,v in report['methods'].items()}
        draws=np.random.default_rng(21286516).integers(0,len(units),(5000,len(units)))
        rivals=np.stack([loss['anchored_433'],loss['anchored_weke_deviation']])
        report['gain_over_reselected_constituent']=paired(loss['equal_deviation_mixture'],rivals,draws)
        report['mixture_sha256']=receipt['files'][path.name]
        return report

    studies = root/'analyses'; adh = studies/ADHERENT; current=studies/CURRENT
    specs = verify_forecasts(adh)
    receipt=json.loads((adh/'outcome_receipt.json').read_text())
    if digest(adh/'outcomes.npz')!=receipt['sha256'] or digest(adh/'global_seal.json')!=receipt['seal_sha256']:
        raise ValueError('Adherent outcome release differs from registered assay')
    roster=pd.read_csv(adh/'roster.csv').set_index('ModelID',verify_integrity=True)
    full={}
    for panel in ('project','shared'):
        with np.load(adh/(panel+'_forecasts.npz')) as bank, np.load(adh/'outcomes.npz') as r:
            models=bank['ids']; rows=roster.loc[models]; rows=rows[rows.primary]; models=rows.index.to_numpy(str)
            targets=bank['genes'][np.isin(bank['genes'], genes)]
            y=r['outcomes'][np.ix_(axis_map(r['ids'],models),axis_map(r['genes'],targets))]
            methods=weke_rows('adherent',models,targets)
            if panel=='shared':
                rr=axis_map(shared_ids,['adherent/'+m for m in models]); cc=axis_map(shared_genes,targets)
                methods.update({name:p[np.ix_(rr,cc)] for name,p in zip(shared_methods,shared_affine)})
            expected=['anchored_433','static_433']+(['affine40_clean_trplet'] if panel=='shared' else [])
            predictions=bank['forecasts']; by_method=axis_map(bank['methods'],expected)
            for name,p in zip(expected,predictions[by_method]):
                methods[name]=p[np.ix_(axis_map(bank['ids'],models),axis_map(bank['genes'],targets))]
            full['adherent_'+panel]=measure('adherent_'+panel,y,methods,rows.PatientID,rows.tissue.to_numpy(str),'anchored_433',targets)
            full['adherent_'+panel]['original_panel']=len(bank['genes'])
            full['adherent_'+panel]['prior_forecast_sha256']=specs['files'][panel+'_forecasts.npz']
            full['adherent_'+panel]['outcome_sha256']=receipt['sha256']

    release=root/'source-archives'/TRAIN
    train=json.loads((current/'training.json').read_text())
    if digest(release)!=train['release_sha256']:
        raise ValueError('Historical Broad assay differs from registration')
    with np.load(current/'training.npz') as t:
        held=t['held_models']; held=held[held!='ACH-003330']; groups=t['groups'][axis_map(t['ids'],held)]
    anchor_file=current/'all/anchor_forecast.npz'
    if digest(anchor_file)!=json.loads((current/'all/anchor_seal.json').read_text())['sha256']:
        raise ValueError('Historical Broad anchor changed')
    with np.load(release) as raw:
        symbols=raw['symbol']; unique=~pd.Index(symbols).duplicated(keep=False)
    with np.load(anchor_file) as bank:
        units=bank['units'][np.isin(bank['units'],groups)]; tissues=bank['tissue'][axis_map(bank['units'],units)]
        targets=bank['genes'][np.isin(bank['genes'],genes)]
        y=patient_means(read_outcome_rows(release,held)[:,unique][:,axis_map(symbols[unique],targets)],groups,units)
        eligible=np.isfinite(y).sum(axis=0)>=5; targets=targets[eligible]; y=y[:,eligible]
        methods={k:patient_means(p,groups,units) for k,p in weke_rows('broad',held,targets).items()}
        expected=['anchor_433_fitted','anchor_433_0']
        for name,p in zip(expected,bank['forecasts'][axis_map(bank['methods'],expected)]):
            methods[name]=p[np.ix_(axis_map(bank['units'],units),axis_map(bank['genes'],targets))]
        full['broad_dome']=measure('broad_dome',y,methods,units,tissues,'anchor_433_fitted',targets)
        full['broad_dome'].update(prior_forecast_sha256=digest(anchor_file),outcome_sha256=train['release_sha256'],original_panel=len(bank['genes']))

    sanger=studies/SANGER; anchor_file=current/'sanger_return_forecast.npz'
    prior=json.loads((current/'sanger_return_seal.json').read_text())
    if digest(anchor_file)!=prior['forecast_sha256'] or digest(sanger/'org_rna.npz')!=prior['native_forecast_sha256']:
        raise ValueError('Historical Sanger frozen model or return changed')
    with np.load(sanger/'org_inputs.npz') as raw, np.load(sanger/'org_rna.npz') as native, np.load(anchor_file) as bank:
        models=bank['ids']; groups=bank['patients']; units=np.unique(groups)
        labels=pd.Series(bank['tissue'],index=groups)
        if (labels.groupby(level=0).nunique()!=1).any():
            raise ValueError('Inconsistent tissue identifier within Sanger donors')
        tissues=labels.groupby(level=0).first().loc[units].to_numpy()
        targets=bank['genes'][np.isin(bank['genes'],genes)]
        rows=axis_map(raw['ids'][raw['held']],models)
        y=patient_means(np.load(sanger/'org_truth.npy')[np.ix_(rows,axis_map(native['genes'],targets))], groups,units)
        methods={k:patient_means(p,groups,units) for k,p in weke_rows('sanger',models,targets).items()}
        expected=['broad_anchored_433','equal_weight_return','variance_adaptive_stack','median']
        for name,p in zip(expected,bank['values'][axis_map(bank['methods'],expected)]):
            methods[name]=patient_means(p[:,axis_map(bank['genes'],targets)],groups,units)
        full['sanger']=measure('sanger',y,methods,units,tissues,'broad_anchored_433',targets)
        full['sanger'].update(prior_forecast_sha256=prior['forecast_sha256'],outcome_sha256=digest(sanger/'org_truth.npy'),original_panel=len(bank['genes']))
    output=study/'mixture/scores.json' if mixture else study/'scores.json'
    output.write_text(json.dumps(dict(forecast_sha256=seal['forecast_sha256'], native_audit=native_audit(root,study), panels=full),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','score','score-mixture'])
    parser.add_argument('root',type=Path); parser.add_argument('study',type=Path)
    args=parser.parse_args()
    if args.action=='freeze':
        freeze(args.root,args.study)
    else:
        score(args.root,args.study,mixture=args.action=='score-mixture')
