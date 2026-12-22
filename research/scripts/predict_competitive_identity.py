"""Rank candidate genetic interventions for an anonymous, measured Feng-scale expression profile."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from competitive_crispri import load
from competitive_identity import anonymous_scores


def identify(bank, seal, profile, targets, limit):
    registry = load(seal)
    if hashlib.sha256(bank.read_bytes()).hexdigest() != registry['bank_sha256']:
        raise ValueError('Fit differs from the registered model')
    with np.load(bank) as fit, np.load(profile, allow_pickle=False) as observed:
        known = fit['targets'].tolist()
        candidates = known if targets is None else targets
        if not candidates or not set(candidates) <= set(known) or len(candidates) != len(set(candidates)):
            raise ValueError('Expected distinct candidate identities from the registered 800')
        panel = observed['genes'].tolist()
        expression = observed['effect']
        if len(panel) != len(set(panel)) or expression.shape != (len(panel),):
            raise ValueError('The measurement must contain one vector and unique gene symbols')
        positions = {g: i for i, g in enumerate(panel)}
        model_genes = fit['genes'].tolist()
        if not set(model_genes) <= set(positions):
            raise ValueError('Some required assay genes are missing')
        query = expression[[positions[g] for g in model_genes]].astype(float)
        model = {k: fit[k] for k in ('xm', 'ym', 'xs', 'ys', 'gene_weight', 'xaxis', 'yaxis')}
        source = fit['source'][[known.index(target) for target in candidates]]
        scores = anonymous_scores(model, registry['chosen'], source, fit['background'], query)
        if limit < 1:
            raise ValueError('Limit must be positive')
        order = np.argsort(-scores, kind='stable')[:limit]
    return dict(
        method=registry['chosen'],
        candidate_count=len(candidates),
        readouts=len(model_genes),
        candidates=[dict(target=candidates[i], similarity=float(scores[i])) for i in order],
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('bank', 'seal', 'profile'):
        cli.add_argument(k, type=Path)
    cli.add_argument('--candidate', action='append')
    cli.add_argument('--limit', type=int, default=10)
    options = cli.parse_args()
    print(json.dumps(identify(options.bank, options.seal, options.profile, options.candidate, options.limit)))
