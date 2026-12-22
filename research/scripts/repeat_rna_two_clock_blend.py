"""Run with python -m scripts.repeat_rna_two_clock_blend earlier.npz predictions.npz."""
import argparse
import json
from pathlib import Path

import numpy as np

from .repeat_rna_two_clock_transfer import clock_features, forecast_panel


def neighbor_mean(reference, targets, query):
    """Match the original distance-weighted direct 32-neighbor regression in bounded memory."""
    reference, targets, query = map(np.asarray,(reference, targets, query))
    if (reference.ndim != 2 or query.ndim != 2 or query.shape[1] != reference.shape[1]
            or targets.shape != (len(reference),) or len(reference) < 32):
        raise ValueError('Expected corresponding reference features, targets and queries')
    prediction = np.empty(len(query))
    for start in range(0,len(query),48):
        block = query[start:start+48]
        distance = np.linalg.norm(block[:,None,:]-reference[None,:,:], axis=2)
        closest = np.argsort(distance,axis=1,kind='stable')[:,:32]
        selected = np.take_along_axis(distance,closest,axis=1)
        # Exact replicates receive all weight in the original estimator.
        weights = np.divide(1.,selected,out=np.zeros_like(selected),where=selected>0)
        exact = (selected==0).any(axis=1)
        weights[exact] = selected[exact]==0
        prediction[start:start+len(block)] = (targets[closest]*weights).sum(1)/weights.sum(1)
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('earlier',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--hours', type=float, help='Interval between the two early sampling times')
    args = parser.parse_args()
    model_dir = Path(__file__).resolve().parents[1]/'models/rna_two_clock_retention'
    model = json.loads((model_dir/'model.json').read_text())
    with np.load(args.earlier,allow_pickle=False) as panel, np.load(model_dir/'neighbors.npz',allow_pickle=False) as bank:
        genes, chrom, counts = panel['genes'], panel['chrom'], panel['early']
        if len(set(genes)) != len(genes):
            raise ValueError('Gene identifiers must be unique')
        hours = args.hours if args.hours is not None else float(panel['hours'])
        accepted, corrected = forecast_panel(genes,chrom,counts,model['exponents'],ridge=model['ridge'],hours=hours)
        predictions = corrected.copy()
        if len(accepted):
            keep = np.isin(genes,accepted)
            f = clock_features(counts[keep])
            f['hours'] = np.full(len(accepted),hours)
            q = np.column_stack([f[name] for name in bank['feature_names']])
            for fold in (0,1):
                mask = chrom[keep]%2==fold
                standardized = (q[mask]-bank[f'mean_{fold}'])/bank[f'scale_{fold}']
                direct = neighbor_mean(bank[f'reference_{fold}'],bank[f'target_{fold}'],standardized)
                predictions[mask] = .5*(corrected[mask]+direct)
    with args.output.open('xb') as f:
        np.savez_compressed(f,genes=accepted,predicted_positive_fraction=predictions)


if __name__ == '__main__':
    main()

