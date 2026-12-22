"""Post-score normalization sensitivity using the deposited average bead signals."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from score_broad_rna_transfer import aggregate
from score_flat90_transfer import ROOT, read_json, require, save, sha
from score_gse26264_withdrawal import REGISTRATION, observed_contrast, platform_rows


def quantile_normalize(values):
    """Give tied intensities the mean of the pooled rank intensities they occupy."""
    reference = np.sort(values, axis=0).mean(axis=1)
    normalized = np.empty_like(values, dtype=float)
    for col in range(values.shape[1]):
        _, inverse, sizes = np.unique(values[:, col], return_inverse=True, return_counts=True)
        starts = np.r_[0, sizes[:-1].cumsum()]
        means = np.add.reduceat(reference, starts) / sizes
        normalized[:, col] = means[inverse]
    return normalized


def check(folder):
    raw = folder / 'non_normalized.txt.gz'
    require(sha(raw) == '9d1cca27612e34bf2cb42a005513471b255273daae51cf254abdf6d27c7c8078',
            'Unexpected raw bead table')
    source_score = ROOT / 'results' / 'gse26264_flat90_withdrawal_score.json.gz'
    primary = read_json(source_score)
    genes = read_json(REGISTRATION)['genes']
    with gzip.open(raw, 'rt') as stream:
        rows = csv.reader(stream, delimiter='\t')
        header = next(rows)
        require(next(rows) == ['Array_Address_Id'] + ['AVG_Signal'] * 12, 'Unexpected bead measure')
        ids, signals = [], []
        for row in rows:
            ids.append(int(row[0].rsplit(':', 1)[1]))
            signals.append([float(x) for x in row[1:]])
    values = np.asarray(signals)
    require(len(set(ids)) == len(ids) == 48803 and values.shape == (48803, 12) and
            np.isfinite(values).all() and np.min(values) > 0, 'Raw table size or range changed')
    index = {address: n for n, address in enumerate(ids)}
    selected = {p for g in primary['genes'].values() for p in g['probe_replicates']}
    addresses = {r['ID']: int(r['Array_Address_Id']) for r in platform_rows(folder / 'series_family.soft.gz')
                 if r['ID'] in selected}
    require(addresses.keys() == selected and len(set(addresses.values())) == len(selected),
            'Ambiguous bead address mapping')
    # Use every released hybridization in the reference distribution, including AREG conditions.
    logged = np.log2(values)
    scaled = {'log2_after_quantile': np.log2(quantile_normalize(values)),
              'quantile_after_log2': quantile_normalize(logged),
              'log2_sample_median': logged - np.median(logged, axis=0),
              'uncorrected_log2': logged}
    cols = [[header[1:].index(f'{arm}, {k}') for k in range(1, 4)] for arm in ('MCF10A', 'MCF10A-EGF')]
    summaries = {}
    for scale, matrix in scaled.items():
        scores, differences = {}, []
        for gene, ref in genes.items():
            pids = list(primary['genes'][gene]['probe_replicates'])
            require(set(pids) <= set(ref['probes']), 'Primary probe set changed')
            counts = {p: [matrix[index[addresses[p]], columns].tolist() for columns in cols] for p in pids}
            observed = observed_contrast(counts, pids)
            differences.append(observed - primary['genes'][gene]['observed_log2'])
            scores[gene] = {arm: abs(pred - observed)
                            for arm, pred in primary['genes'][gene]['predicted_log2'].items()}
        panel = aggregate(scores, sorted(scores))
        summaries[scale] = dict(mae=panel['mae'], skill_vs_constant=panel['skill_vs_constant'],
                                genes_improved=panel['genes_better_than_constant'],
                                mean_abs_difference_from_submitted=float(np.mean(np.abs(differences))),
                                max_abs_difference_from_submitted=float(np.max(np.abs(differences))))
    return dict(primary_score_sha256=sha(source_score), raw_sha256=sha(raw), raw_probes=len(ids),
                included_genes=len(genes), all_hybridizations=header[1:], summaries=summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    save(args.output, check(args.source_folder))
