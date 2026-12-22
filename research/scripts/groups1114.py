"""Aggregate public RNA matrices into the frozen groups without exporting identifiers."""
import csv
import gzip
import json
from pathlib import Path
import sys
import warnings

import numpy as np

from scripts.learn1113 import normalize
from scripts.panels1106 import crosswalk, match, metadata
from scripts.transfer1096 import digest


def dense_sums(path, expected, group):
    genes, columns = [], []
    assigned = group >= 0
    with gzip.open(path, 'rb') as f:
        header = next(csv.reader([f.readline().decode()]))
        if not match(header, expected)['same_order']:
            raise ValueError('Different cell order')
        for line in f:
            gene, raw = line.split(b',', 1)
            values = np.fromstring(raw, sep=',')
            if len(values) != len(group) or not np.isfinite(values).all() or values.min() < 0:
                raise ValueError('Invalid dense count row')
            genes.append(gene.strip(b'"').decode())
            columns.append(np.bincount(group[assigned], values[assigned]))
    return genes, np.column_stack(columns)


def sparse_sums(path, gene, group):
    """Sum triplets in bounded blocks. Negative indices mark excluded genes or cells."""
    width = gene.max() + 1
    counts = np.zeros((group.max() + 1, width))
    seen = 0
    with gzip.open(path, 'rb') as f:
        shape = next(line for line in f if not line.startswith(b'%'))
        n, m, expected = map(int, shape.split())
        if (n, m) != (len(gene), len(group)):
            raise ValueError('Coordinate dimensions')
        while lines := f.readlines(4 << 20):
            rows = np.fromstring(b''.join(lines), sep=' ').reshape(-1, 3)
            if not np.isfinite(rows).all() or rows[:, 2].min() < 0:
                raise ValueError('Invalid sparse counts')
            coords = rows[:, :2].astype(int)
            if not np.array_equal(coords, rows[:, :2]) or coords.min() < 1:
                raise ValueError('Expected positive integer coordinates')
            i, j = coords.T - 1
            g, c = gene[i], group[j]
            valid = (g >= 0) & (c >= 0)
            np.add.at(counts.ravel(), c[valid] * width + g[valid], rows[valid, 2])
            seen += len(rows)
    if seen != expected:
        raise ValueError('Truncated matrix')
    return counts


def contrast(counts, genes, panel, eligible):
    return normalize(counts, genes, panel, np.zeros(len(counts), int))[eligible]


def sparse_table(folder, prefix, labels):
    with gzip.open(folder / (prefix + 'features.tsv.gz'), 'rt') as f:
        features = list(csv.reader(f, delimiter='\t'))
    pick = np.array([a.startswith('ENSG') and c == 'Gene Expression' for a, b, c in features])
    names = [b for (a, b, c), use in zip(features, pick, strict=True) if use]
    gene = np.full(len(pick), -1)
    gene[pick] = np.arange(len(names))
    with gzip.open(folder / (prefix + 'barcodes.tsv.gz'), 'rt') as f:
        columns = [row.strip() for row in f]
    match(columns, list(labels))
    roster = sorted(set(labels.values()))
    indexes = {key: i for i, key in enumerate(roster)}
    group = np.array([indexes.get(labels.get(c), -1) for c in columns])
    matrix = sparse_sums(folder / (prefix + 'matrix.mtx.gz'), gene, group)
    return names, matrix, np.bincount(group[group >= 0])


def oulu(folder):
    with gzip.open(next(folder.glob('*metadata.csv.gz')), 'rt') as f:
        reader = csv.reader(f)
        next(reader)
        cells, conditions, models = zip(*(r[:3] for r in reader))
    keys = sorted(set(zip(models, conditions)))
    group_id = {key: i for i, key in enumerate(keys)}
    group = np.array([group_id[pair] for pair in zip(models, conditions)])
    genes, matrix = dense_sums(next(folder.glob('*highqualitycells_rawcounts.csv.gz')), list(cells), group)
    for model in sorted(set(models)):
        mask = np.array([key[0] == model for key in keys])
        yield model, genes, matrix[mask], np.bincount(group)[mask]


def cornell(folder):
    rows = metadata(next(folder.glob('*metadata.csv.gz')), '', 'sample', 'hormone')
    for num in range(1, 4):
        library = f'endoc{num}'
        prefix = f'GSE277402_ChemPerturb-Seq_Library_{num}.'
        labels = {c.removeprefix(library + 'fil_'): t for c, s, t in rows if s == library}
        yield library, *sparse_table(folder, prefix, labels)


def dspin(folder):
    for block in ('MULT-15', 'MULT-19'):
        prefix = f'GSE327727_{block}_'
        rows = metadata(folder / (prefix + 'metadata.csv.gz'), 'cell_barcode', 'sample_id')
        tags = metadata(folder / (prefix + 'tags_info.csv.gz'), 'sample_id')
        crosswalk([s for c, s in rows], [t for t, in tags])
        labels = {c: s for c, s in rows if s != 'unknown'}
        yield block, *sparse_table(folder, prefix, labels)


PROGRAMS = {'GSE274905': oulu, 'GSE277402': cornell, 'GSE327727': dspin}
EXPECTED = {'JHOS2': 46, 'PDC2': 46, 'PDC3': 46, 'endoc1': 19, 'endoc2': 18, 'endoc3': 16,
            'MULT-15': 48, 'MULT-19': 48}


def build(reserve, work):
    roster = json.loads(Path('results/validation1106_sources.json').read_text())['rna']['studies']
    spec = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    panel = spec['visible'] + spec['hidden']
    report = {}
    for program, reader in PROGRAMS.items():
        folder = reserve / 'rna' / program
        for file in roster[program]['files']:
            if digest(folder / file['file']) != file['sha256']:
                raise ValueError('Acquisition digest mismatch')
        for name, genes, counts, sizes in reader(folder):
            full = contrast(counts, genes, panel, sizes >= 20)
            x, y = np.hsplit(full, 2)
            coverage = [int(np.isfinite(v).all(0).sum()) for v in (x, y)]
            if min(coverage) < 256 or len(full) != EXPECTED[name]:
                raise ValueError(f'Eligibility changed for {name}')
            rec = dict(program=program, assigned=int(sizes.sum()), eligible_cells=int(sizes[sizes >= 20].sum()),
                       groups=len(x), coverage=coverage)
            for part, values in [('input', x), ('held', y)]:
                path = work / 'rna' / f'{name}_{part}.npy'
                np.save(path, values)
                rec[part] = digest(path)
            report[name] = rec
            print(name, rec['groups'], file=sys.stderr, flush=True)
    if set(report) != set(EXPECTED) or sum(r['assigned'] for r in report.values()) != 185942:
        raise ValueError('Incomplete test roster')
    return report


if __name__ == '__main__':
    warnings.filterwarnings('error', category=DeprecationWarning, message='string or file could not be read.*')
    print(json.dumps(build(*map(Path, sys.argv[1:])), indent=2))
