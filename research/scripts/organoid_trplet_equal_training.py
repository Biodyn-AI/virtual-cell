"""Fit the archived fixed TrPLet recipe on the exact organoid development sets."""
import argparse
import json
from pathlib import Path

import numpy as np

from organoid_trplet import digest, fit_one
from organoid_trplet_score import axis_map


def scaled_features(train, query, tissues, query_tissues):
    labels = np.unique(tissues)
    train = np.column_stack([train, np.asarray(tissues)[:, None] == labels]).astype(float)
    query = np.column_stack([query, np.asarray(query_tissues)[:, None] == labels]).astype(float)
    active = train.std(0) > 1e-8
    train_mean, train_sd = train[:, active].mean(0), train[:, active].std(0)
    return (train[:, active] - train_mean) / train_sd, (query[:, active] - train_mean) / train_sd


def predict_targets(train, query, outcomes, features=5000):
    # All source features are standardized. The archived Sanger refit ranks by covariance.
    scores = abs(train.T @ (outcomes - outcomes.mean(0)))
    return np.column_stack([fit_one(train, outcomes[:, j], query, f'N{features}_SVR',
                                    scores=scores[:, j]) for j in range(outcomes.shape[1])])


def train_equal_budgets(studies, folder, orgseal):
    with np.load(folder / 'train.npz') as frozen:
        genes, groups, ids = frozen['target'], frozen['group'], frozen['query_ids']
    org = studies / '2026-11-30-organoid-fitness'
    assay = studies / '2026-11-30-organoid-assay'
    if digest(org / 'org_inputs.npz') != json.loads(orgseal.read_text())['files']['org_inputs.npz']:
        raise ValueError('Sanger source inputs differ from the original held-patient freeze')
    if digest(assay / 'priors.npz') != json.loads((assay / 'assay_seal.json').read_text())['input_sha']:
        raise ValueError('Cross-laboratory source inputs differ from the frozen donor exclusions')
    with np.load(org / 'org_inputs.npz') as full, np.load(assay / 'priors.npz') as transfer:
        held = full['held']
        xs, qs = scaled_features(full['expr'][~held], full['expr'], full['tissue'][~held], full['tissue'])
        xb, qb = scaled_features(transfer['ox'], transfer['qx'], transfer['ot'], transfer['qt'])
        ys = full['y'][:, axis_map(full['genes'], genes)]
        yb = transfer['oy'][:, axis_map(transfer['genes'], genes)]
        query_ids = np.concatenate([transfer['ids'], full['ids']])
        if not np.array_equal(query_ids, ids):
            raise ValueError('Supplemental query order differs from published comparator')
        exposure = dict(sanger_source_organoids=len(ys), sanger_source_patients=len(set(full['patient'][~held])),
                        broad_source_organoids=len(yb), broad_source_patients=len(set(transfer['org_patients'])))
    predictions = []
    for start in range(0, len(genes), 25):
        indices = slice(start, start + 25)
        broad = predict_targets(xb, qb, yb[:, indices])
        sanger = predict_targets(xs, qs, ys[:, indices])
        predictions.append(np.vstack([broad, sanger]))
        if start % 250 == 0:
            print(f'Completed {start + broad.shape[1]} of {len(genes)} targets', flush=True)
    forecast = np.hstack(predictions)
    if not np.isfinite(forecast).all():
        raise ValueError('Equal-training fit produced nonfinite forecasts')
    destination = folder / 'equal_training_predictions.npz'
    np.savez_compressed(destination, genes=genes, group=groups, ids=ids, p=forecast)
    receipt = dict(file=destination.name, sha256=digest(destination), genes=len(genes), **exposure)
    (folder / 'equal_training_seal.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['studies', 'folder', 'orgseal']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    train_equal_budgets(args.studies, args.folder, args.orgseal)
