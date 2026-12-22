"""Mask seven cell-surface protein measurements on a common PBMC panel."""

import gzip
import hashlib
from pathlib import Path

import numpy as np


BACKBONE = ('CD3', 'CD20', 'CD25', 'CD27', 'CD45RO', 'CD69', 'CD57', 'CD127',
            'TIGIT', 'CD226', 'CD279', 'CD103', 'CD107a', 'CD155', 'CD275',
            'CD154', 'ICOS', 'CCR6', 'CXCR5', 'CD1c')
TARGETS = ('CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA', 'HLA-DR')
ALIASES = {'CD3-1': 'CD3', 'CD4-1': 'CD4', 'CD56-1': 'CD56', 'CD275-1': 'CD275',
           'CD278': 'ICOS', 'CD196': 'CCR6', 'CD185': 'CXCR5', 'DNAM_1_CD226': 'CD226',
           'PD1_CD279': 'CD279', 'ICOSL': 'CD275', 'ICOSL_CD275': 'CD275', 'CD40L': 'CD154',
           'CD40L_CD154': 'CD154', 'BDCA1': 'CD1c', 'BDCA1_CD1c': 'CD1c'}


def marker_indices(labels):
    canonical = [ALIASES.get(item, item) for item in labels]
    markers = BACKBONE + TARGETS
    bad = [name for name in markers if canonical.count(name) != 1]
    if bad:
        raise ValueError(f'Unexpected surface panel for {bad}')
    return [canonical.index(name) for name in markers]


def input_order(sample, barcodes, backbone):
    if len(set(barcodes)) != len(barcodes):
        raise ValueError('Repeated barcodes in a sample')
    keys = [hashlib.sha256(f'surface-v1/{sample}/{code}'.encode()).digest() for code in barcodes]
    good = np.flatnonzero(backbone.sum(axis=1) > 0)
    return np.array(sorted(good, key=keys.__getitem__), dtype=int)


def first_column(file):
    with gzip.open(file, 'rt') as stream:
        return np.array([line.strip().split('\t')[0] for line in stream])


def development(folder):
    import pandas as pd
    from scipy.io import mmread

    prefix = 'GSM5008738_ADT_3P-'
    ids = first_column(folder / (prefix + 'barcodes.tsv.gz'))
    features = first_column(folder / (prefix + 'features.tsv.gz'))
    meta = pd.read_csv(folder / 'GSE164378_sc.meta.data_3P.csv.gz', index_col=0, usecols=[0, 7, 8])
    assert meta.index.is_unique and set(ids) == set(meta.index)
    meta = meta.loc[ids]
    counts = mmread(folder / (prefix + 'matrix.mtx.gz')).tocsr()
    assert counts.shape == (len(features), len(ids))
    table = counts[marker_indices(features)].toarray().T
    return {f'{donor}_{visit}': table[indices] for (donor, visit), indices in
            meta.groupby(['donor', 'time']).indices.items()}


def receiving(folder, site, sample):
    from scipy.sparse import csc_matrix

    if site == 'Novartis':
        import h5py
        path = folder / f'GSE345981_{sample}_filtered_feature_bc_matrix.h5'
        with h5py.File(path) as source:
            group = source['matrix']
            barcode = group['barcodes'][:].astype(str)
            features = group['features']
            is_protein = features['feature_type'][:].astype(str) == 'Antibody Capture'
            labels = np.where(is_protein, features['id'][:].astype(str), '')
            counts = csc_matrix((group['data'][:], group['indices'][:], group['indptr'][:]),
                                shape=tuple(group['shape'][:]))
    else:
        from scipy.io import mmread
        prefix = sample + '_'
        with gzip.open(folder / (prefix + 'features.tsv.gz'), 'rt') as stream:
            labels = [line.split('\t')[0] if line.strip().endswith('Antibody Capture') else ''
                      for line in stream]
        barcode = first_column(folder / (prefix + 'barcodes.tsv.gz'))
        counts = mmread(folder / (prefix + 'matrix.mtx.gz')).tocsc()
    if counts.shape != (len(labels), len(barcode)):
        raise ValueError('Count matrix and barcode panel differ')
    return barcode, counts, marker_indices(labels)


def split(folder, site, sample, *, outcomes=False):
    """Select query rows using only the backbone panel, then slice the requested columns."""
    barcode, counts, indices = receiving(folder, site, sample)
    backbone = counts[indices[:len(BACKBONE)]].toarray().T
    order = input_order(sample, barcode, backbone)
    references, queries = order[:128], order[128:896]
    if len(queries) < 256:
        raise ValueError(f'Too few cells for {sample}')
    selected = queries if outcomes else references
    observed = counts[:, selected][indices[len(BACKBONE):]].toarray().T
    if outcomes:
        return dict(ids=barcode[queries], y=observed)
    return dict(ids=barcode[queries], reference_ids=barcode[references], x=backbone[references],
                y=observed, query=backbone[queries], total=len(barcode), eligible=len(order))


def prepare(root):
    folder = Path(root) / 'sources'
    calibration = root / 'calibration'
    calibration.mkdir(exist_ok=True)
    for site, pattern, suffix in [('Novartis', 'GSE345981_*_filtered*', '_filtered_feature_bc_matrix.h5'),
                                  ('FredHutch', 'GSM98*-A_matrix*', '_matrix.mtx.gz')]:
        for path in sorted(folder.glob(pattern)):
            if not path.name.endswith(suffix):
                continue
            sample = path.name.removeprefix('GSE345981_').removesuffix(suffix)
            output = calibration / f'{site}-{sample}.npz'
            if not output.exists():
                np.savez_compressed(output, **split(folder, site, sample))
                print(output.stem, flush=True)

