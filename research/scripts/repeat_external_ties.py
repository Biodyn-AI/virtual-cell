"""Identify exact and numerical ties in the primary fields without reranking them."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


TOLERANCE = 2e-11


def audit(scores, names, stats):
    """Use the original accumulation order for equality after verifying the saved losses."""
    if (scores.ndim != 2 or scores.shape[1] != len(names) or not np.isfinite(scores).all()
            or len(set(names)) != len(names) or stats['competitors'] != len(names) - 1):
        raise ValueError('Different rival field')
    means = scores.mean(0)
    if 'every_fixed_rival' in stats:
        table = stats['every_fixed_rival']
        stored = np.array([table[name]['loss'] for name in names[:-1]] + [stats['loss']])
        if set(table) != set(names[:-1]) or not np.allclose(stored, means, atol=TOLERANCE, rtol=0.):
            raise ValueError('Fixed comparison table disagrees with participant losses')
        means = stored
    others = means[:-1]
    best = others.min()
    if (stats['winner'] != names[others.argmin()] or stats['rank'] != 1 + (others < means[-1]).sum()
            or stats['rival_loss'] != best or stats['loss'] != means[-1]):
        raise ValueError('Different primary ranking')

    def ties(value, *, near=False):
        delta = np.abs(others - value)
        selected = ((delta > 0) & (delta <= TOLERANCE)) if near else (delta == 0)
        return [names[i] for i in np.flatnonzero(selected)]

    return dict(rivals_at_minimum=ties(best), rivals_equal_to_nominee=ties(means[-1]),
                near_minimum_only=ties(best, near=True), near_nominee_only=ties(means[-1], near=True))


def run(paths):
    fields = {}
    for protocol, path in zip((219, 220, 221), paths, strict=True):
        with gzip.open(path) as stream:
            report = json.load(stream)
        if report['protocol'] != protocol or set(report['sites']) != {'Immuno', 'CAVA'}:
            raise ValueError('Different comparison or study')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        sites = {k: audit(np.asarray(row['scores']), row['methods'], row['primary'])
                 for k, row in report['sites'].items()}
        fields[str(protocol)] = dict(sites=sites, sha256=digest)
        del report
    return dict(tolerance=TOLERANCE, comparisons=fields)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('paths', nargs=3, type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    summary = run(args.paths)
    with args.output.open('x') as out:
        json.dump(summary, out, indent=2)
        out.write('\n')
