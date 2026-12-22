"""Apply historical gene-specific multipliers to three archived donor evaluations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from organoid_adherent_score import verify_forecasts
from organoid_adherent_transfer import STUDY, SCREEN, registry
from organoid_fitness_score import patient_means
from organoid_gene_shrinkage import fit_slopes
from organoid_recipient_calibration import read_outcome_rows
from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def assess(truth, previous, changed, tissues, comparator_scores, previous_name):
    if truth.shape != previous.shape or truth.shape != changed.shape:
        raise ValueError('Forecast shape mismatch')
    count = len(truth)
    boot = np.random.default_rng(998659).multinomial(count, np.full(count, 1/count), 4000)
    weights = np.vstack([np.ones(count), boot])
    mae = np.nanmean(abs(truth - changed), axis=1)
    old_mae = np.nanmean(abs(truth - previous), axis=1)
    references = comparator_scores['methods']
    np.testing.assert_allclose(old_mae, references[previous_name]['per_group_mae'], rtol=0, atol=8e-8)
    matrix = np.array([info['per_group_mae'] for info in references.values()])
    best_mae = matrix.mean(1).min()
    best_name = list(references)[matrix.mean(1).argmin()]
    old_r = weighted_correlation(truth, previous, tissues, weights)
    new_r = weighted_correlation(truth, changed, tissues, weights)
    def interval(d):
        return dict(value=float(d[0]), ci95=np.quantile(d[1:], [.025,.975]).tolist())
    return dict(donors=count, genes=truth.shape[1], measured=int(np.isfinite(truth).sum()),
                new_mae=float(mae.mean()), original_mae=float(old_mae.mean()),
                best_previous=best_name, best_previous_mae=float(best_mae),
                mae_gain=interval(weights @ (old_mae - mae) / count),
                gain_over_best=interval((weights@matrix.T).min(1) / count - weights@mae/count),
                new_within_tissue=float(new_r[0]), previous_within_tissue=float(old_r[0]),
                within_tissue_gain=interval(new_r-old_r), improved_donors=int((mae<old_mae).sum()),
                per_donor_mae=mae.tolist(), previous_per_donor_mae=old_mae.tolist())


def dome_data(root, genes):
    fit = root/'analyses/2026-12-05-organoid-recipient-current36'
    release = root/'source-archives'/SCREEN/'organoid_94_gene_effect.npz'
    if digest(release) != json.loads((fit/'training.json').read_text())['release_sha256']:
        raise ValueError('Dome release differs')
    with np.load(fit/'training.npz') as b:
        held = b['held_models']
        held = held[held!='ACH-003330']
        groups = b['groups'][axis_map(b['ids'],held)]
    with np.load(release) as raw:
        symbols = raw['symbol']
        unique = ~pd.Index(symbols).duplicated(keep=False)
    dome = read_outcome_rows(release,held)[:,unique][:,axis_map(symbols[unique],genes)]
    with np.load(fit/'all/anchor_forecast.npz') as bank:
        if not np.array_equal(bank['genes'],genes):
            raise ValueError('Dome anchor and parameter genes disagree')
        keep = np.isin(bank['units'],groups)
        actual = patient_means(dome,groups,bank['units'][keep])
        tissue = bank['tissue'][keep]
        previous = bank['forecasts'][bank['methods'].tolist().index('anchor_433_fitted'),keep].astype(float)
        static = bank['anchor_433']
    valid = np.isfinite(actual).sum(0)>=5
    return actual, previous, static, tissue, valid


def evaluate(root):
    studies = root / 'analyses'
    folder = studies / '2026-12-05-organoid-gene-shrinkage'
    fit = studies / '2026-12-05-organoid-recipient-current36'
    study = studies / STUDY
    with np.load(folder/'weights.npz') as z:
        genes, slopes = z['genes'], z['weights']
        baseline_weight = float(z['global_slope'])
        if baseline_weight != 1.:
            raise ValueError('Archived unmodified Broad forecast assumes a unit slope')
        report = dict(prior_sd=float(z['prior']), grid=z['grid'].tolist(), training_mae=z['losses'].tolist(),
                      training_donors=int(z['donors']), weight_quantiles=np.quantile(slopes,[0,.25,.5,.75,1]).tolist(),
                      weight_limits=[int((slopes==0).sum()), int((slopes==2).sum())],
                      parameter_sha256=digest(folder/'weights.npz'), evaluations={})
    # Check whether unrelated training donors would give a similar multiplier.
    with np.load(folder/'training.npz') as training:
        deviation = training['deviation']
        residual = training['truth'] - training['anchors']
    rng = np.random.default_rng(69232)
    split_similarity = []
    for _ in range(100):
        halves = np.split(rng.permutation(len(residual)), 2)
        first, second = [fit_slopes(deviation[h], residual[h], baseline_weight, report['prior_sd']) for h in halves]
        split_similarity.append([np.corrcoef(first,second)[0,1], np.median(abs(first-second)),
                                 np.mean(np.sign(first-baseline_weight)==np.sign(second-baseline_weight))])
    report['split_half_training_diagnostic'] = dict(fields=['correlation','median_abs_difference','same_direction'],
                                                      median=np.median(split_similarity,axis=0).tolist(),
                                                      split_groups=100,donors_per_half=len(residual)//2)
    panels = report['evaluations']
    verify_forecasts(study)
    receipt = json.loads((study/'outcome_receipt.json').read_text())
    if receipt['sha256'] != digest(study/'outcomes.npz'):
        raise ValueError('Adherent observation differs from its original release')
    with np.load(study/'outcomes.npz') as z:
        raw = z['outcomes']
        symbols = z['genes']
        samples = registry(root).loc[z['ids']]
        donors = samples.primary.to_numpy()
    scores = json.loads((study/'scores.json').read_text())
    for name in ('project','shared'):
        with np.load(study/(name+'_forecasts.npz')) as bank:
            target = bank['genes']
            methods = bank['methods'].tolist()
            if not np.array_equal(bank['ids'],samples.index):
                raise ValueError('Adherent forecast donor order differs')
            values = bank['forecasts']
            previous = values[methods.index('anchored_433'),donors].astype(float)
            static = values[methods.index('static_433'),donors].astype(float)
        changed = static + slopes[axis_map(genes,target)]*(previous-static)
        actual = raw[donors][:,axis_map(symbols,target)]
        panels['adherent_'+name] = assess(actual, previous, changed, samples.tissue.to_numpy()[donors],
                                          scores[name+'_primary'], 'anchored_433')

    actual, previous, static, tissue, valid = dome_data(root, genes)
    changed = static + slopes*(previous-static)
    scores = json.loads((fit/'all/scores_anchor_exclude_ACH-003330.json').read_text())
    panels['dome'] = assess(actual[:,valid], previous[:,valid], changed[:,valid], tissue, scores, 'anchor_433_fitted')

    native = studies/'2026-11-30-organoid-fitness'
    with np.load(fit/'sanger_return_components_forecast.npz') as bank, np.load(fit/'sanger_return_parameters.npz') as params:
        target = bank['genes']
        if not np.array_equal(params['genes'],target):
            raise ValueError('Sanger source and destination genes disagree')
        methods, values = bank['methods'].tolist(), bank['values']
        previous = values[methods.index('equal_weight_return')].astype(float)
        broad_deviation = values[methods.index('broad_registered')].astype(float)-params['source_center']
        changed = previous + .5*(slopes[axis_map(genes,target)]-baseline_weight)*broad_deviation
        ids, donors, labels = bank['ids'], bank['patients'], bank['tissue']
    with np.load(native/'org_inputs.npz') as b, np.load(native/'org_rna.npz') as old:
        row = axis_map(b['ids'][b['held']],ids)
        col = axis_map(old['genes'],target)
    actual = np.load(native/'org_truth.npy')[np.ix_(row,col)]
    units = np.unique(donors)
    tissue = np.array([np.unique(labels[donors==d]).item() for d in units])
    scores = json.loads((fit/'sanger_return_components_scores.json').read_text())
    panels['sanger'] = assess(patient_means(actual,donors,units), patient_means(previous,donors,units),
                              patient_means(changed,donors,units), tissue,scores,'equal_weight_return')
    (folder/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    evaluate(parser.parse_args().root)
