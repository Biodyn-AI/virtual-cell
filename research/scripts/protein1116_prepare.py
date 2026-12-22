"""Form a prospective within-capture reference/query split from two 1107 archives."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from scripts.protein1107 import MARKERS, panel, sha

PLAN = '13e02c4d1e0fa1eea47ed6eff883422704c8ace7bf546a2fbc6c8f64536609e3'
INVENTORY = '615e3c0f4c5f0d70f0451a4eec6e2ccb772d76708425c0c8f8d310a4736d3e73'
STUDIES = {'Hamburg': 'GSE285659', 'Newcastle': 'GSE280319'}


def antibodies(rows):
    indices = {}
    for i, (identifier, display, kind) in enumerate(rows):
        if kind != 'Antibody Capture':
            continue
        name = panel([display])['present']
        if name != panel([identifier])['present'] or (name and name[0] in indices):
            raise ValueError('Ambiguous antibody mapping')
        if name:
            indices[name[0]] = i
    if set(indices) != set(MARKERS):
        raise ValueError('Incomplete antibody panel')
    return [indices[m] for m in MARKERS]


def select(matrix, rows, unfiltered):
    if not unfiltered:
        return np.arange(matrix.shape[1])
    genes = np.array([row[2] == 'Gene Expression' for row in rows])
    counts = matrix[genes]
    depth = np.asarray(counts.sum(axis=0)).ravel()
    return np.flatnonzero((depth >= 500) & (np.diff(counts.indptr) >= 200))


def blocks(eligible, program, capture):
    order = np.random.default_rng([1116, program, capture]).permutation(eligible)
    n = min(4, len(order) // 896)
    return order[:896 * n].reshape(n, 896)


def prepare(folder, files, filename, program, capture):
    item = files[filename]
    path, dictionary = folder / filename, folder / item['dictionary']
    if sha(path) != item['sha256'] or sha(dictionary) != files[dictionary.name]['sha256']:
        raise ValueError('Candidate file changed')
    with gzip.open(dictionary, 'rt') as features:
        rows = list(csv.reader(features, delimiter='\t'))
    channels = antibodies(rows)
    with gzip.open(path, 'rb') as stream, threadpool_limits(limits=1):
        matrix = mmread(stream).tocsc()
    if (list(matrix.shape) != item['shape'] or len(rows) != matrix.shape[0]
            or matrix.dtype.kind not in 'ui' or np.min(matrix.data) < 0):
        raise ValueError('Unexpected count matrix')
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    eligible = select(matrix, rows, program == 0)
    draws = blocks(eligible, program, capture)
    # Copy only the 11 antibody channels on the preselected columns.
    table = matrix[:, draws.ravel()][channels].toarray().T.reshape(len(draws), 896, 11)
    return table, dict(filename=filename, available=len(eligible), draws=len(draws),
                       feature_rows=channels, matrix_sha256=item['sha256'])


def main(source, out):
    catalog = Path('results/protein1107_files.json')
    if sha(catalog) != INVENTORY or sha(Path('docs/protein1116_plan.md')) != PLAN:
        raise ValueError('Changed plan or input manifest')
    inventory = json.loads(catalog.read_text())['acquisitions']
    visible, hidden, audit = {}, {}, {}
    for program, (name, study) in enumerate(STUDIES.items()):
        files = inventory[study]
        matrices = sorted(k for k in files if k.endswith('_matrix.mtx.gz'))
        if len(matrices) != 3:
            raise ValueError('Unexpected capture roster')
        for capture, filename in enumerate(matrices, 1):
            cells, record = prepare(source / 'private', files, filename, program, capture)
            key = name + str(capture)
            audit[key] = record
            visible[key + '_reference'] = cells[:, :128]
            visible[key + '_query'] = cells[:, 128:, :5]
            hidden[key] = cells[:, 128:, 5:]
            print(key, record['available'], record['draws'], flush=True)
    for filename, arrays in [('visible.npz', visible), ('hidden.npz', hidden)]:
        path = out / filename
        with path.open('xb') as f:
            np.savez(f, **arrays)
        audit[filename] = sha(path)
    with (out / 'samples.json').open('x') as f:
        json.dump(dict(plan=PLAN, catalog=INVENTORY, audit=audit), f, indent=2)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
