"""Forecast an independent organoid fitness assay batch per measurement budget."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_fitness import base, select_pilot
from organoid_fitness_deviations import simplex_weights


CULTURES = ('HCM-SANG-0273-C18', 'HCM-SANG-0543-C15', 'WTSI-OESO_308')
IDS = ('SIDM01314', 'SIDM02028', 'SIDM02190')
REFERENCES = ('plasmid', 'early')


def affine(source, target, forecast):
    source = np.asarray(source, dtype=float)
    dx = source - source.mean()
    slope = dx @ (target-target.mean()) / max(dx @ dx, 1e-12)
    return target.mean() + slope*(forecast-source.mean())


def mixed_forecast(experts, target, bins, eligible):
    stack = np.stack(list(experts.values()), axis=-1).astype(float)
    def weights(mask):
        design = stack[0,mask] - target[mask].mean()
        centered = target[mask] - target[mask].mean()
        return simplex_weights(design.T @ design, design.T @ centered)
    shared = weights(eligible)
    forecast = stack @ shared
    for level in np.unique(bins):
        selected = bins == level
        if (eligible & selected).sum() >= 3:
            local = .75*weights(eligible & selected) + .25*shared
            forecast[:,selected] = stack[:,selected] @ local
    return forecast


def residual_fraction(source_mean, residual, eligible):
    # Variation explained by source-mean deciles estimates the structured share
    # of the calibration discrepancy. Transfer of that share is tested on other donors.
    bins = np.searchsorted(np.quantile(source_mean[eligible], np.arange(1,10)/10), source_mean)
    structured = np.zeros_like(residual)
    for level in np.unique(bins[eligible]):
        keep = (bins==level) & eligible
        structured[keep] = np.mean(residual[keep])
    return float(np.clip(np.var(structured[eligible])/max(np.var(residual[eligible]),1e-12),0,1))


def forecast(inputs, assay, output):
    output.mkdir(exist_ok=True, parents=True)
    first_columns = [c+'.batch1.plasmid' for c in CULTURES]
    cal_columns = [CULTURES[0]+'.batch2.'+r for r in REFERENCES]
    first_table = pd.read_csv(assay,usecols=['gene',*first_columns,*cal_columns]).set_index('gene')
    if not first_table.index.is_unique:
        raise ValueError('Ambiguous assay gene identifiers')
    with np.load(inputs) as bank:
        ids, patients, held, all_genes, tissue = (bank[n] for n in ('ids','patient','held','genes','tissue'))
        qidx = np.array([ids.tolist().index(i) for i in IDS])
        if held[qidx].tolist() != [False, True, True]:
            raise ValueError('Patient partition differs from the frozen source release')
        training = ~held & ~np.isin(patients,patients[qidx])
        available = np.isin(all_genes,first_table.dropna(subset=[*cal_columns,first_columns[0]]).index)
        genes = all_genes[available]
        y = bank['y'][training[~held]][:,available]
        expression = bank['expr'][:,available]
    pilot = select_pilot(y)
    eligible = np.ones(len(genes),bool)
    eligible[pilot] = False
    first = first_table.loc[genes,first_columns].to_numpy(dtype=float).T
    if not np.isfinite(first[:,pilot]).all():
        raise ValueError('A selected pilot measurement is missing')
    # Convert observed pilot values onto the historical training scale using
    # the calibration culture alone. Nonpilot measurements of test cultures
    # never enter any RNA or pilot features.
    historical_center = np.median(y,axis=0)
    pilot_inputs = affine(first[0],historical_center,first[:,pilot])
    raw = base(expression[training],y,expression[qidx],tissue[training],tissue[qidx],pilot,pilot_inputs)
    variability = np.median(abs(y-historical_center),axis=0)
    bins = np.searchsorted(np.quantile(variability[eligible],[.25,.5,.75]),variability)
    seal = {'inputs_sha256':hashlib.sha256(inputs.read_bytes()).hexdigest(),'patients':patients[qidx].tolist(),
            'development_patients':len(set(patients[training])),'development_profiles':int(training.sum()),
            'genes':len(genes),'pilot_genes':genes[pilot].tolist(),'files':{},'residual_fractions':{}}
    for ref, col in zip(REFERENCES, cal_columns):
        target = first_table.loc[genes,col].to_numpy()
        for budget in ('rna','pilot','full'):
            allowed = {k:v for k,v in raw.items() if budget!='rna' or not k.startswith('pilot_')}
            if budget=='full':
                allowed['copy_first'] = first
            experts = {k:affine(v[0,eligible],target[eligible],v) for k,v in allowed.items()}
            predictions = {**allowed, **{'affine_'+k:v for k,v in experts.items()}}
            predictions['calibration_donor'] = np.broadcast_to(target,first.shape)
            chosen = mixed_forecast(experts,target,bins,eligible)
            predictions['calibrated_mixture'] = chosen
            residual = target-chosen[0]
            fraction = residual_fraction(historical_center,residual,eligible)
            predictions['source_residual_mixture'] = chosen+fraction*residual
            for weight in (.25,.5,1.):
                predictions[f'mixture_residual_{weight}'] = chosen + weight*residual
            if budget=='full':
                change = target-first[0]
                predictions['copy_common_shift'] = first + np.median(change[eligible])
                predictions['copy_gene_shift'] = first + change
                predictions['half_gene_shift'] = first + .5*change
            path = output/f'{ref}_{budget}.npz'
            np.savez_compressed(path,genes=genes[eligible],ids=ids[qidx][1:],methods=np.array(list(predictions)),
                                predictions=np.stack([m[1:,eligible] for m in predictions.values()]).astype('f4'))
            seal['files'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            seal['residual_fractions'][f'{ref}_{budget}'] = fraction
    (output/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','assay','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    forecast(args.inputs,args.assay,args.output)
