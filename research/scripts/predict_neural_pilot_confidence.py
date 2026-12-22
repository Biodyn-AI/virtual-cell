"""Prioritize interventions from two RNA pilot groups without access to held outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from competitive_confidence import rank_targets
from neural_pilot_confidence import pilot_scores


def prioritize(path):
    with np.load(path, allow_pickle=False) as pilot:
        genes = pilot['genes'].astype(str)
        targets = pilot['targets'].astype(str)
        profiles = pilot['profiles'].astype(float)
    if genes.ndim != 1 or targets.ndim != 1 or profiles.shape != (2, len(targets), len(genes)):
        raise ValueError('Expected two pilot groups with matching intervention and gene axes')
    if len(genes)<2 or len(set(genes))!=len(genes) or len(set(targets))!=len(targets) or not np.isfinite(profiles).all():
        raise ValueError('Supply unique identities and genes with a finite measurement for each')
    scores = pilot_scores(profiles)
    margin = dict(zip(targets, scores['margin']))
    matched = dict(zip(targets, scores['matched']))
    return [dict(intervention=name, pilot_margin=float(margin[name]), pilot_correlation=float(matched[name]),
                 selected=i < len(targets)//2) for i, name in enumerate(rank_targets(margin))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilots', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(prioritize(args.pilots), indent=2, allow_nan=False)+'\n')
