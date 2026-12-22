"""1128 technical antibody mapping and independent hidden-query archive."""
import csv
import gzip
from pathlib import Path
import sys

import numpy as np
from openpyxl import load_workbook
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from scripts.five_expected_rank_run import checked, read, write
from scripts.protein1107 import MARKERS, sha
from scripts.protein1116_prepare import INVENTORY, select

PLAN = '1ac2757b4923060f0c0e4fda975d3736b379abc3d75e7b1cdcb5407e004ec780'
STUDIES = {'UPMC': 'GSE168264', 'LaJolla': 'GSE213282', 'Columbia': 'GSE229791'}
CODES = ['0034', '0085', '0154', '0390', '0088', '0072', '0046', '0081', '0050', '0047', '0063']
SUPPLEMENTS = {
    '41598_2022_24371_MOESM5_ESM.xlsx': '486cf453122d7bb92d519d55dceb02a3b08d8aae53dbc5d736164ad807056fc9',
    'mmc3.xlsx': '0cc0705a396ace2d74f0284cfa3a9322f5f306ac366d27a23b4cfc3b79edcf01'
}


def indices(names, desired):
    if any(names.count(m) != 1 for m in desired) or len(set(desired)) != len(desired):
        raise ValueError('Missing or ambiguous antibody row')
    return [names.index(m) for m in desired]


def keys(out):
    first, second = [load_workbook(checked(out / f, h), read_only=True) for f, h in SUPPLEMENTS.items()]
    try:
        # Keep only reagent names and codes from the published dictionaries.
        names = [r[0] for r in first.active.iter_rows(min_row=2, max_col=1, values_only=True)]
        indices(names, MARKERS)
        key = second['TotalSeq-A Antibodies']
        pairs = list(key.iter_rows(min_row=2, min_col=2, max_col=3, values_only=True))
        ids = indices([s.split(' (')[0] for s, _ in pairs], ['anti-human ' + m for m in MARKERS])
        return [pairs[i][1] for i in ids]
    finally:
        first.close()
        second.close()


def draws(eligible, program, capture):
    n = min(4, len(eligible) // 896)
    selection = np.random.default_rng([1128, program, capture]).permutation(eligible)
    return selection[:896*n].reshape(n, 896)


def table(path, sep, desired, display=None):
    skip = 1 if display is None else 2
    names, rows = [], {}
    with gzip.open(path, 'rt') as f:
        reader = csv.reader(f, delimiter=sep)
        n = len(next(reader))
        for row in reader:
            names.append(row[0])
            if row[0] in desired:
                if display is not None and row[1].split('_(')[0] != 'anti-human_' + display[desired.index(row[0])]:
                    raise ValueError('Antibody barcode and displayed label disagree')
                rows[row[0]] = np.asarray(row[skip:], dtype=np.float64)
    order = indices(names, desired)
    values = np.column_stack([rows[m] for m in desired])
    if len(values) not in (n-skip, n-skip+1) or not np.isfinite(values).all() or np.min(values) < 0 \
            or not np.equal(values, np.floor(values)).all():
        raise ValueError('Expected integer counts and consistent column lengths')
    return values.astype(np.int64), order


def sparse(path, dictionary, expected):
    with gzip.open(dictionary, 'rt') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    order = indices([r[1] if r[2] == 'Antibody Capture' else None for r in rows], MARKERS)
    if [rows[i][0] for i in order] != ['TotalSeqC_C' + k for k in CODES]:
        raise ValueError('Reagent identifier mismatch')
    with gzip.open(path, 'rb') as f, threadpool_limits(limits=1):
        matrix = mmread(f).tocsc()
    if list(matrix.shape) != expected or matrix.dtype.kind not in 'ui' or np.min(matrix.data) < 0:
        raise ValueError('Unexpected sparse table')
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    eligible = select(matrix, rows, True)
    return matrix[:, eligible][order].toarray().T, order


def prepare(source, out):
    checked(Path('docs/protein1128_plan.md'), PLAN)
    inventory = read(checked(Path('results/protein1107_files.json'), INVENTORY))['acquisitions']
    barcodes = keys(out)
    visible, hidden, audit = {}, {}, {}
    for program, (site, accession) in enumerate(STUDIES.items()):
        files = inventory[accession]
        matrices = sorted(k for k in files if 'features.tsv' not in k)
        for capture, filename in enumerate(matrices, 1):
            item = files[filename]
            path = checked(source / 'private' / filename, item['sha256'])
            if site == 'UPMC':
                labels = [m + '-A' + code for m, code in zip(MARKERS, CODES, strict=True)]
                cells, order = table(path, ',', labels)
            elif site == 'Columbia':
                cells, order = table(path, '\t', barcodes, MARKERS)
            else:
                name = item['dictionary']
                dictionary = checked(source / 'private' / name, files[name]['sha256'])
                cells, order = sparse(path, dictionary, item['shape'])
            sampled = cells[draws(np.arange(len(cells)), program, capture)]
            key = site + str(capture)
            visible[key + '_reference'] = sampled[:, :128]
            visible[key + '_query'] = sampled[:, 128:, :5]
            hidden[key] = sampled[:, 128:, 5:]
            audit[key] = dict(filename=filename, sha256=item['sha256'], available=len(cells),
                              draws=len(sampled), features=order)
            print(key, len(cells), len(sampled), flush=True)
    for name, arrays in [('visible.npz', visible), ('hidden.npz', hidden)]:
        with (out / name).open('xb') as f:
            np.savez(f, **arrays)
        audit[name] = sha(out / name)
    write(out / 'samples.json', dict(plan=PLAN, code=sha(Path(__file__)), supplements=SUPPLEMENTS,
                                      inventory=INVENTORY, audit=audit))


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
