"""Reconstruct the issued p21 mixtures and measure their actual mechanistic contribution."""
import json
from pathlib import Path
import sys

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def reconstruct(columns, weights, issued):
    np.testing.assert_allclose(sum(weights.values()), 1, atol=1e-12, rtol=0)
    forecast = sum(weight * columns['intact' if name == 'barr' else name]
                   for name, weight in weights.items())
    np.testing.assert_allclose(forecast, issued, rtol=0, atol=1e-12)
    return float(np.max(np.abs(forecast - issued)))


def diagnose(folder):
    signed = json.loads((folder/'issue_restore.json').read_text())
    registry = json.loads((folder/'issued.json').read_text())['groups']
    report = {}
    for group, source in registry.items():
        file = folder/'conventional'/(group+'.npz')
        side = file.with_suffix('.json')
        if digest(side) != source['sources']['conventional'] or digest(file) != json.loads(side.read_text())['output']:
            raise ValueError(f'Original issue differs for {group}')
        with np.load(file) as bank:
            columns = dict(zip(bank['names'], bank['values'].T, strict=True))
            weights = json.loads(str(bank['weights']))
        intact = columns['intact']
        prior = columns['barr_raw_intact']
        change = np.abs(columns['candidate'] - columns['matched_ablation'])
        report[group] = dict(
            original=digest(file), cells=len(intact), weights=weights,
            intact_reconstruction_error=reconstruct(columns, weights['intact'], columns['candidate']),
            ablation_reconstruction_error=reconstruct(columns, weights['ablated'], columns['matched_ablation']),
            prior_min=float(prior.min()), prior_max=float(prior.max()), prior_sd=float(prior.std()),
            corrected_sd=float(intact.std()), corrected_at_boundary=float(np.mean((intact==0)|(intact==1))),
            corrected_ridge_correlation=float(np.corrcoef(intact,columns['ridge'])[0,1]),
            largest_prediction_change=float(change.max()), mean_prediction_change=float(change.mean()),
        )
    save_json(folder/'mechanistic_weight_diagnosis.json', dict(issue=signed['release'],groups=report,
              target_data_used_by_diagnostic=False))


if __name__ == '__main__':
    diagnose(Path(sys.argv[1]))
