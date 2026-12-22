"""Forecast the next interval's conversion-positive RNA fractions using historic sequence estimates."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .repeat_rna_two_clock_transfer import clock_features, forecast_panel


ENSEMBL_GENE = re.compile(r"(ENSG[0-9]{11})(?:\.[0-9]+)?")


def gene_lookup_key(gene):
    """Unify byte and text IDs and remove numeric versions only from human Ensembl genes."""
    if isinstance(gene, bytes):
        gene = gene.decode('utf-8', errors='surrogateescape')
    if isinstance(gene, str):
        match = ENSEMBL_GENE.fullmatch(gene)
        if match:
            return match[1]
    return gene


def sequence_features(genes, recent, scores, training_median):
    """Use the donor median for an unmeasured gene and retain its missingness indicator."""
    available = np.array([gene in scores for gene in genes], dtype=float)
    values = np.array([scores.get(gene, training_median) for gene in genes], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Sequence estimates must be finite or omitted from the table')
    return values, available, values * recent


def forecast(genes, chrom, counts, hours, scores, model):
    """Apply the saved physical equation and chromosome-specific regression to early counts."""
    if not np.isfinite(hours) or hours <= 0:
        raise ValueError('Use a positive sampling interval in hours')
    genes, chrom, counts = map(np.asarray, (genes, chrom, counts))
    if genes.ndim != 1:
        raise ValueError('Expected a one-dimensional array of gene identifiers')
    keys = np.asarray([gene_lookup_key(gene) for gene in genes])
    prior = {gene_lookup_key(gene): value for gene, value in scores.items()}
    if len(prior) != len(scores):
        raise ValueError('Sequence gene IDs must be unique after matching Ensembl versions')
    # Eligibility checks also reject early rows that refer to the same stable gene.
    eligible, physical = forecast_panel(keys, chrom, counts, model['exponents'])
    if len(eligible) == 0:
        return genes[:0], physical
    keep = np.isin(keys, eligible)
    features = clock_features(counts[keep])
    features['hours'] = np.full(len(eligible), hours)
    estimates = physical.copy()
    # The donor fits exclude genes on the same chromosome parity as the receiving genes.
    parity = chrom[keep] % 2
    for fold in (0, 1):
        selected = parity == fold
        fit = model['folds'][str(fold)]
        rna, available, interaction = sequence_features(
            eligible[selected], features['recent'][selected], prior, fit['training_sequence_median']
        )
        extra = {'saluki': rna, 'available': available, 'recent_times_saluki': interaction}
        correction = np.full(selected.sum(), float(fit['intercept']))
        for name, coefficient in fit['weights'].items():
            values = extra[name] if name in extra else features[name][selected]
            correction += values * coefficient
        estimates[selected] = np.clip(physical[selected] + correction, 0, 1)
    return genes[keep], estimates


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('earlier', type=Path, help='NPZ with genes, chrom and two early count matrices')
    parser.add_argument('sequence', type=Path, help='NPZ with unique Ensembl genes and Saluki scores in mean')
    parser.add_argument('output', type=Path)
    parser.add_argument('--hours', type=float, help='Time between early samples; defaults to hours in the input')
    args = parser.parse_args()
    model_path = Path(__file__).resolve().parents[1] / 'models/rna_two_clock_retention/saluki_ridge.json'
    model = json.loads(model_path.read_text())
    with np.load(args.earlier, allow_pickle=False) as earlier, np.load(args.sequence, allow_pickle=False) as sequence:
        ids = sequence['genes']
        prior = sequence['mean']
        if ids.ndim != 1 or prior.shape != ids.shape or len(set(ids)) != len(ids) or not np.isfinite(prior).all():
            raise ValueError('Expected one finite published sequence estimate per unique gene')
        hours = args.hours if args.hours is not None else float(earlier['hours'])
        accepted, estimates = forecast(earlier['genes'], earlier['chrom'], earlier['early'],
                                       hours, dict(zip(ids, prior)), model)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, genes=accepted, predicted_positive_fraction=estimates)
