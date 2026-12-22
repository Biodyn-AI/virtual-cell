"""Verify GSE291286 participant, specimen, library and panel keys without assay values."""
import argparse
import csv
import gzip
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

import h5py

from scripts.repeat_surface_data import BACKBONE, TARGETS


PANEL = ('CD3', 'CD20', 'CD25', 'CD27', 'CD45RO', 'CD69', 'CD57 Recombinant', 'CD127 (IL-7R?)',
         'TIGIT (VSTM3)', 'CD226 (DNAM-1)', 'CD279 (PD-1)', 'CD103 (Integrin ?E)', 'CD107a (LAMP-1)',
         'CD155 (PVR)', 'CD275 (B7-H2, ICOSL)', 'CD154', 'CD278 (ICOS)', 'CD196 (CCR6)', 'CD185 (CXCR5)',
         'CD1c', 'CD4', 'CD8a', 'CD14', 'CD19', 'CD56', 'CD45RA', 'HLA-DR')
HDF5 = ('CD3', 'CD20', 'CD25', 'CD27.1', 'CD45RO', 'CD69.1', 'CD57', 'CD127--IL-7Ra',
        'TIGIT--VSTM3', 'CD226--DNAM-1.1', 'CD279--PD-1', 'CD103', 'CD107a--LAMP-1',
        'CD155--PVR', 'CD275--B7-H2--ICOSL', 'CD154', 'CD278--ICOS', 'CD196--CCR6',
        'CD185--CXCR5', 'CD1c', 'CD4.2', 'CD8a', 'CD14.2', 'CD19.1', 'CD56--NCAM',
        'CD45RA', 'HLA-DR')


def identifier_rows(path, names_at=113536593, rows_at=113536984):
    """Project the first four fields and row names of this specific gzip/XDR RDS.

    Seek over the other columns by uncompressed offset. Validate the R tags before
    decoding each allowed identifier vector. Never deserialize the entire frame.
    """
    with gzip.open(path, 'rb') as stream:
        def integer():
            return struct.unpack('>i', stream.read(4))[0]

        def check(ok):
            if not ok:
                raise ValueError('Unexpected XVIR RDS layout')

        def string():
            check(integer() & 255 == 9)
            size = integer()
            check(0 < size < 256)
            return stream.read(size).decode()

        check(stream.read(2) == b'X\n' and integer() == 3)
        stream.seek(8, 1)
        check(integer() == 5 and stream.read(5) == b'UTF-8' and integer() == 787 and integer() == 18)
        check(integer() == 16)
        n = integer()
        columns = [[string() for _ in range(n)]]
        for _ in range(2):
            check(integer() == 16 and integer() == n)
            columns.append([string() for _ in range(n)])
        check(integer() == 13 and integer() == n)
        pools = struct.unpack(f'>{n}i', stream.read(4*n))
        stream.seek(names_at)
        check(integer() == 5 and stream.read(5) == b'names' and integer() == 16 and integer() == 18)
        check([string() for _ in range(4)] == ['library_id','CoLabs_patient','CoLabs_sample','pool_id'])
        stream.seek(rows_at)
        check(integer() == 9 and stream.read(9) == b'row.names' and integer() == 16 and integer() == n)
        for library, person, sample, pool in zip(*columns, pools, strict=True):
            yield library, person, sample, pool, string()


def capacity(counts):
    best = Counter()
    for (person, *_), size in counts.items():
        best[person] = max(best[person], size)
    return dict(units=len(counts), units_ge_896=sum(n>=896 for n in counts.values()),
                participants_ge_896=sum(n>=896 for n in best.values()),
                smallest_person_max=min(best.values()))


def audit(rows, files, panel):
    with gzip.open(panel, 'rt') as stream:
        names = [row['name'] for row in csv.DictReader(stream)]
    if any(names.count(key) != 1 for key in PANEL):
        raise ValueError('Missing or ambiguous panel marker')

    barcodes, library_pool, sample_owner = defaultdict(set), {}, {}
    pools, libraries = defaultdict(set), defaultdict(set)
    sample_cells, pool_cells, library_cells = Counter(), Counter(), Counter()
    for library, person, sample, pool, code in rows:
        if (not code.startswith(library+'_') or code in barcodes[library]
                or not sample.startswith(person+'-') or sample_owner.setdefault(sample,person) != person
                or pool <= 0 or library_pool.setdefault(library,pool) != pool):
            raise ValueError('Inconsistent XVIR identifier')
        barcodes[library].add(code)
        pools[sample].add(pool)
        libraries[sample].add(library)
        sample_cells[person,sample] += 1
        pool_cells[person,sample,pool] += 1
        library_cells[person,sample,library] += 1
    panels = set()
    for path in files:
        match = re.fullmatch(r'GSM[0-9]+_XVIR1-POOL-SCC([0-9]+)\.h5',path.name)
        if match is None:
            raise ValueError('Unrecognized XVIR file name')
        library = 'XVIR1-POOL-SCG'+match[1]
        with h5py.File(path, 'r') as source:
            ids = source['unknown/barcodes'][:].astype(str)
            features = tuple(source['unknown/gene_names'][:].astype(str))
        if len(set(ids)) != len(ids) or set(ids) != barcodes.pop(library, None):
            raise ValueError('Barcodes disagree with metadata')
        if any(features.count(key) != 1 for key in HDF5):
            raise ValueError('Missing or ambiguous feature name')
        panels.add(features)
    if barcodes or len(panels) != 1:
        raise ValueError('Missing libraries or inconsistent panels')
    mapping = dict(zip(BACKBONE+TARGETS,zip(PANEL,HDF5,strict=True),strict=True))
    return dict(participants=len(set(sample_owner.values())), libraries=len(library_pool),
                pools=len(set(library_pool.values())), cells=sum(sample_cells.values()),
                features=len(panels.pop()), mapping=mapping,
                multi_library_samples=sum(len(v)>1 for v in libraries.values()),
                multi_pool_samples=sum(len(v)>1 for v in pools.values()),
                sample=capacity(sample_cells), sample_pool=capacity(pool_cells),
                sample_library=capacity(library_cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root = parser.parse_args().root
    columns = identifier_rows(root/'metadata/gse291286-cells.rds')
    files = sorted((root/'reserved/Xvir').glob('GSM*.h5'))
    print(json.dumps(audit(columns, files, root/'metadata/gse291286-panel.csv.gz'),indent=2))
