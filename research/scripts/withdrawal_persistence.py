"""Estimate reversible and persistent RNA responses using independent donor cultures."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from count_shrinkage_withdrawal import count_anchors
from cross_line_withdrawal import LINES, OFF, counts, hash_file, read, save

ROOT = Path(__file__).resolve().parents[1]
LIGANDS = ('TGFB1', 'EGF')


def retention(day, persistent):
    if not np.isfinite(day) or day < 0 or not 0 <= persistent <= 1:
        raise ValueError("Expected nonnegative time and a persistent fraction in [0,1]")
    return persistent + (1. - persistent) * 2. ** (-day)


def fit_memory(square, cross):
    """Solve the one-parameter regression and add one common-prior observation per gene."""
    if not np.isfinite(square).all() or not np.isfinite(cross).all() or min(square) < 0 or square.sum() <= 0:
        raise ValueError("Invalid donor sufficient statistics")
    shared = float(np.clip(cross.sum() / square.sum(), 0., 1.))
    return shared, np.clip((cross + shared) / (square + 1.), 0., 1.)


def nearest_transfer(donor, gene, on, off):
    # Normalize time to the original exposure. Average ties, even across exposure lengths.
    candidates = [(abs(day / duration - off / on), genes[gene])
                  for duration, clocks in donor.items() for day, genes in clocks.items() if gene in genes]
    if not candidates:
        raise ValueError("Gene missing in donor")
    nearest = min(d for d, _ in candidates)
    return mean(value for d, value in candidates if abs(d - nearest) <= 1e-12)


def freeze(directory, results):
    registered = read(results / 'cross_line_withdrawal_frozen.json.gz')
    for name, digest in registered['sha256'].items():
        if hash_file(directory / name) != digest:
            raise ValueError(f"Changed Cook input {name}")
    symbols = sorted({g for line in LINES for ligand in LIGANDS for g in registered['seeds'][line][ligand]['genes']})
    index = {g: i for i, g in enumerate(symbols)}
    square = np.zeros((2, len(symbols)))
    cross = np.zeros_like(square)
    conditions = np.zeros(len(symbols), int)
    donor_mcf7 = [{}, {}]
    for line in LINES:
        for ligand in LIGANDS:
            seed = registered['seeds'][line][ligand]
            washout = counts(directory, line, ligand, False)
            if seed['genes'] != washout['genes']:
                raise ValueError("Donor feature axis does not match")
            start, observed = np.array(seed['counts']), np.array(washout['counts'])
            good = (start.min(axis=1) >= 10) & (observed.min(axis=1) >= 10)
            inds = [index[g] for g, keep in zip(seed['genes'], good) if keep]
            conditions[inds] += 1
            for control in (0, 1):
                x = count_anchors(start[:, control], start[:, 2])['shrunk'][good]
                sister = start[:, 1 - control]
                y = np.log2(observed[good] / observed.sum(axis=0)) - np.log2(sister[good] / sister.sum())[:, None]
                # y = transient*x + (1-transient)*x*rho; fit only the second coefficient.
                transient = 2. ** -OFF
                design = x[:, None] * (1 - transient)
                square[control, inds] += (design ** 2).sum(axis=1)
                cross[control, inds] += (design * (y - x[:, None] * transient)).sum(axis=1)
                if line == 'MCF7':
                    donor_mcf7[control][ligand] = {
                        symbols[i]: {'start': float(initial), 'day3': float(late)}
                        for i, initial, late in zip(inds, x, y[:, -1])}
    fitted = []
    for control in (0, 1):
        shared, memory = fit_memory(square[control], cross[control])
        fitted.append({'shared': shared, 'by_gene': {g: float(v) for g, v, n in zip(symbols, memory, conditions) if n}})
    return {'fractions': fitted, 'MCF7': donor_mcf7, 'sources': registered['sha256'],
            'prior_inputs_sha256': hash_file(results / 'cross_line_withdrawal_frozen.json.gz')}


def predictions(start, day, shared, by_gene, duration):
    # The geometric time course operates on log2 fold. Abundance-relaxation baselines
    # reproduce the earlier two-day, duration-sensitive and half-amplitude forecasts.
    def abundance(fraction):
        if fraction == 0:
            return 0.
        if fraction == 1:
            return start
        return float(np.logaddexp(np.log1p(-fraction), np.log(fraction) + start * np.log(2)) / np.log(2))
    return {'untreated': 0., 'persist': start, 'half_amplitude': abundance(.5),
            'two_day_abundance': abundance(2 ** (-day / 2)), 'two_day_log': start * 2 ** (-day / 2),
            'duration_abundance': abundance(2 ** (-day / (duration / 2))),
            'common_memory': start * retention(day, shared), 'gene_memory': start * retention(day, by_gene)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    fit = sub.add_parser('freeze')
    fit.add_argument('cook', type=Path)
    fit.add_argument('output', type=Path)
    predict = sub.add_parser('predict')
    predict.add_argument('fits', type=Path)
    predict.add_argument('gene')
    predict.add_argument('--initial-log2', type=float, required=True)
    predict.add_argument('--days-on', type=float, required=True)
    predict.add_argument('--days-off', type=float, required=True)
    args = parser.parse_args()
    if args.action == 'freeze':
        frozen = freeze(args.cook, ROOT / 'results')
        frozen['code_sha256'] = hash_file(Path(__file__))
        frozen['plan_sha256'] = hash_file(ROOT / 'docs/WITHDRAWAL_PERSISTENCE_PLAN.md')
        save(args.output, frozen)
    else:
        if not np.isfinite(args.initial_log2) or not np.isfinite(args.days_on) or args.days_on <= 0:
            parser.error('Expected finite initial log fold and positive induction duration')
        memory = read(args.fits)['fractions'][0]
        print(json.dumps(predictions(args.initial_log2, args.days_off, memory['shared'],
                                     memory['by_gene'].get(args.gene, memory['shared']), args.days_on), indent=2))
