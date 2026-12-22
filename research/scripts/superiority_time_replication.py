"""Fit assay-held-out CDK2 mixtures for either the 6 h release or the 12 h drug-pulse landmark."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from superiority_time_fit import mix, simplex_weights
from superiority_time_release import adapt, expected_curves
from vhcell.landmark_transfer import LandmarkTransfer


def weights_at_horizons(predictions, truth, groups):
    pooled = simplex_weights(predictions, truth, groups)
    horizon_weights = []
    for j in range(truth.shape[1]):
        individual = simplex_weights({k:p[:,j:j+1] for k,p in predictions.items()}, truth[:,j:j+1], groups)
        horizon_weights.append({k:.5*(pooled[k]+individual[k]) for k in pooled})
    return pooled, horizon_weights


def train(history, min_model):
    ids, groups, early, future = (history[k] for k in ('ids', 'groups', 'x', 'y'))
    panels = np.array([label.split('/')[0] for label in groups])
    bank_rows, observed_rows, labels = [], [], []
    for panel in np.unique(panels):
        fitting = panels != panel
        for arm in np.unique(groups[~fitting]):
            take = np.flatnonzero(groups == arm)
            query, truth = early[take], future[take]
            base, shapes = expected_curves(early[fitting],future[fitting],groups[fitting],query,min_model)
            for draw in range(4):
                order = sorted(range(len(take)),key=lambda i: hashlib.sha256(f'{draw}/{ids[take[i]]}'.encode()).digest())
                calibration = np.asarray(order[:12])
                testing = np.isfinite(truth).all(1)
                testing[calibration] = False
                bank = adapt(query,calibration,truth[calibration],base,shapes)
                bank_rows.append({k:v[testing] for k,v in bank.items()})
                observed_rows.append(truth[testing])
                labels.extend([arm]*testing.sum())
        print('historical validation complete', panel, flush=True)
    bank = {k:np.concatenate([row[k] for row in bank_rows]) for k in bank_rows[0]}
    observed = np.concatenate(observed_rows)
    conventional = {k:v for k,v in bank.items() if not k.startswith(('conditional_', 'matched_regime', 'pooled_regimes'))}
    weights = {}
    for family, members in [('historical', conventional), ('conditional', bank)]:
        pooled, separate = weights_at_horizons(members, observed, np.array(labels))
        weights[family+'_stack'] = pooled
        weights[family+'_horizon'] = separate
    return weights


def add_mixtures(predictions, weights):
    full = dict(predictions)
    for name, setting in weights.items():
        if isinstance(setting, list):
            full[name] = np.column_stack([mix(predictions, w)[:,j] for j,w in enumerate(setting)])
        else:
            full[name] = mix(predictions, setting)
    return full


def run(folder, clock, assays):
    history = np.load(folder/f'{clock}_multi_history.npz')
    min_model = LandmarkTransfer.load(folder/'cdk2_levels.npz')
    weight_file = folder/f'{clock}_multi_weights.json'
    if not weight_file.exists():
        weight_file.write_text(json.dumps(train(history, min_model),indent=2)+'\n')
    weights = json.loads(weight_file.read_text())
    for assay in assays:
        inputs, references = (np.load(folder/f'{assay}_{part}.npz') for part in ('pilots','reference'))
        ids, groups, early, calibration = (inputs[k] for k in ('ids','groups','x','cal'))
        np.testing.assert_array_equal(ids[calibration],references['ids'])
        predictions = {}
        for arm in np.unique(groups):
            same = groups == arm
            future = references['y'][references['groups']==arm]
            base, shapes = expected_curves(history['x'],history['y'],history['groups'],early[same],min_model)
            bank = add_mixtures(adapt(early[same],calibration[same],future,base,shapes),weights)
            for method, values in bank.items():
                predictions.setdefault(method,np.empty((len(ids),values.shape[1])))[same]=values
        names = sorted(predictions)
        dest = folder/f'{assay}_predictions.npz'
        np.savez_compressed(dest,ids=ids[~calibration],groups=groups[~calibration],methods=names,
                            p=np.stack([predictions[k][~calibration] for k in names]))
        receipt = {'predictions':hashlib.sha256(dest.read_bytes()).hexdigest(),'n':int((~calibration).sum()),'methods':len(names)}
        (folder/f'{assay}_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('sealed',assay,receipt,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('clock',choices=('release','pulse'))
    parser.add_argument('assays',nargs='+')
    opts=parser.parse_args()
    run(opts.folder,opts.clock,opts.assays)
