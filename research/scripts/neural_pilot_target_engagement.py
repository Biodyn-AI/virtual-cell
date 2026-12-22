"""Compare intended-target RNA changes across the four registered H9 and CHOOSE groups."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, load_npz
from neural_transfer_v2_choose import combine, merge, natural_key
from neural_transfer_v2_h9_score import pooled
from neural_yale_raw_audit import independent_means
from neural_yale_target_engagement import matching_effect, summarize
from ucla_npc_score import digest


def h9_groups(study, targets):
    path = study / 'raw/selected-original-counts.npz'
    expected = json.loads(path.with_suffix('.json').read_text())
    if digest(path) != expected['sha256']:
        raise ValueError('H9 counts changed')
    with np.load(path) as a, np.load(study / 'h9-all.npz') as observed:
        genes = a['genes'].tolist()
        labels = list(zip([int(b.rsplit('-', 1)[1]) for b in a['barcodes']], a['target'].tolist()))
        lanes = observed['lanes']
        groups = [(lane, target) for lane in lanes for target in [*targets, 'non-targeting']]
        populated = set(labels)
        called = [group for group in groups if group in populated]
        called_groups = set(called)
        included = [i for i, label in enumerate(labels) if label in called_groups]
        matrix = csc_matrix((a['data'], a['indices'], a['indptr']), shape=(len(genes), len(labels)))
        complete, sizes = independent_means(matrix[:, included], genes, [labels[i] for i in included], called, targets)
        present = np.array([group in populated for group in groups])
        means = np.zeros((len(groups), len(targets)))
        counts = np.zeros(len(groups), dtype=int)
        means[present] = complete
        counts[present] = sizes
        counts = counts.reshape(len(lanes), -1)
        np.testing.assert_array_equal(counts, observed['counts'])
        means = means.reshape(len(lanes), len(targets) + 1, len(targets))
    return [pooled(means, counts, np.flatnonzero((lanes - 1) % 4 == group))[0] for group in range(4)]


def choose_groups(study, source, targets):
    path = study / 'selected-radial-glia-raw.npz'
    record = json.loads((study / 'selected-radial-glia-raw.json').read_text())
    features = source / 'choose/raw-verified/raw-rna-genes.txt'
    barcodes = study / 'selected-radial-glia-barcodes.txt'
    if any(digest(file) != record[key] for file, key in [(path, 'sha256'), (features, 'row_axis_sha256'), (barcodes, 'column_axis_sha256')]):
        raise ValueError('CHOOSE selected counts or axes changed')
    with gzip.open(study / 'selected-cells.tsv.gz', 'rt') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    if [r['barcode'] for r in rows] != barcodes.read_text().splitlines():
        raise ValueError('CHOOSE selected barcode order changed')
    fields = ('batch', 'lineage', 'target', 'status')
    labels = [tuple(row[k] for k in fields) for row in rows]
    with np.load(study / 'choose-observed.npz') as a:
        groups = list(zip(*(a[k].tolist() for k in fields)))
        batches = sorted(set(a['all_libraries'].tolist()), key=natural_key)
        means, counts = independent_means(load_npz(path), features.read_text().splitlines(), labels, groups, targets)
        np.testing.assert_array_equal(counts, a['size'])
    effects, n = combine(groups, counts, means, batches, targets, 'NT')
    return [merge(effects, n, np.arange(len(batches)) % 4 == group)[0] for group in range(4)]


def analyze(analysis, source, output):
    rows = {}
    for key, coverage in [('h9', 'h9-pilot/coverage.json'), ('choose', 'NT/coverage.json')]:
        study = analysis / key
        targets = json.loads((study / coverage).read_text())['eligible']
        matrices = h9_groups(study, targets) if key == 'h9' else choose_groups(study, source, targets)
        keys = ('versus_local_control', 'versus_other_interventions', 'rank_fraction')
        effects = {k: [] for k in keys}
        # Matrices have already had their registered local controls subtracted.
        for matrix in matrices:
            for k, shift in zip(keys, matching_effect(matrix, np.zeros(len(targets)))):
                effects[k].append(shift)
        rows[key] = dict(targets=targets, outputs=summarize(effects))
    output.write_text(json.dumps(dict(retrospective=True, studies=rows), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('analysis', 'source', 'output'):
        parser.add_argument(name, type=Path)
    analyze(**vars(parser.parse_args()))
