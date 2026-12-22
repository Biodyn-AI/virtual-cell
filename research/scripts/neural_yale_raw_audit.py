"""Recompute every eligible Yale gene and group mean with an independent per-cell loop."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from ucla_npc_score import digest


def independent_means(raw, raw_genes, cell_labels, target_axis, gene_axis):
    if raw.format != 'csc' or raw.shape != (len(raw_genes), len(cell_labels)):
        raise ValueError('Raw sparse matrix and labeled axes differ')
    gene_index = {gene: i for i, gene in enumerate(gene_axis)}
    readouts = np.array([gene_index.get(gene, -1) for gene in raw_genes])
    if not np.array_equal(np.sort(readouts[readouts >= 0]), np.arange(len(gene_axis))):
        raise ValueError('Every registered readout must have exactly one raw row')
    target_index = {name: i for i, name in enumerate(target_axis)}
    totals = np.zeros((len(target_axis), len(gene_axis)))
    sizes = np.zeros(len(target_axis), dtype=int)
    for col, target in enumerate(cell_labels):
        start, stop = raw.indptr[col:col + 2]
        counts = raw.data[start:stop]
        # The normalization denominator includes all quantified genes, including excluded targets.
        depth = counts.sum(dtype=np.int64)
        if depth <= 0:
            raise ValueError('Selected cell has zero depth')
        columns = readouts[raw.indices[start:stop]]
        selected = columns >= 0
        group = target_index[target]
        totals[group, columns[selected]] += np.log1p(counts[selected].astype(float) * 53912 / depth)
        sizes[group] += 1
    if np.any(sizes == 0):
        raise ValueError('An archived observation has no assigned raw cells')
    return totals / sizes[:, None], sizes


def check(directory, raw_root, output):
    records = []
    for lane in range(1, 5):
        original = json.loads((raw_root / f'lane-{lane}.json').read_text())
        for name, value in original['sha256'].items():
            if digest(raw_root / name) != value:
                raise ValueError(f'Raw archive checksum mismatch in {name}')
        raw = load_npz(raw_root / f'lane-{lane}-raw.npz')
        with np.load(raw_root / f'lane-{lane}-axis.npz') as axes, np.load(directory / f'lane-{lane}.npz') as observed:
            if len(set(axes['barcodes'].tolist())) != raw.shape[1]:
                raise ValueError('Selected barcode axis is incomplete or contains duplicates')
            labels = axes['target'].tolist()
            raw_genes = [feature.split('\t')[1] for feature in axes['features']]
            profiles, sizes = independent_means(raw, raw_genes, labels, observed['targets'].tolist(),
                                                observed['genes'].tolist())
            np.testing.assert_array_equal(sizes, observed['counts'])
            delta = float(np.max(np.abs(profiles - observed['means'])))
            np.testing.assert_allclose(profiles, observed['means'], atol=1e-12, rtol=1e-12)
            records.append(dict(lane=lane, genes=len(observed['genes']), cells=int(sizes.sum()),
                                groups=len(sizes), nonzero=raw.nnz, max_abs_error=delta))
    output.write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory', 'raw_root', 'output'):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
