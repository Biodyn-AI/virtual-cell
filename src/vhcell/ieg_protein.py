"""Whole-cell amounts across the complexes in the SPARCED observable table."""
import csv
from hashlib import sha256
import io
import math

import numpy as np


OBSERVABLE_SHA = '1658d1e5ad80fe69caf08e67c4bad56e309dec69a3d50a64572d6b806da2c8b7'
NATIVE_COLUMNS = {'FOS': 'Fos', 'MYC': 'Myc', 'ATR':'ATR', 'EIF4EBP1':'EIF4EBP1', 'GRB2':'G2'}


def read_observables(path):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != OBSERVABLE_SHA:
        raise ValueError('SPARCED protein observable table checksum mismatch')
    return payload.decode()


def protein_observers(table, selection, species, locations, volumes):
    genes = [name.strip() for name in selection.split(',')]
    if len(set(genes)) != len(genes) or any(gene not in NATIVE_COLUMNS for gene in genes):
        raise ValueError('Select unique total-protein symbols from '+', '.join(NATIVE_COLUMNS))
    rows = csv.reader(io.StringIO(table), delimiter='\t')
    header = next(rows)
    columns = {gene: header.index(NATIVE_COLUMNS[gene]) for gene in genes}
    coordinates = {name: i for i, name in enumerate(species)}
    observers = {gene: [] for gene in genes}
    seen = set()
    for row in rows:
        name = row[0]
        if name in seen or len(row) != len(header):
            raise ValueError('Duplicate or malformed protein observable row')
        seen.add(name)
        for gene, column in columns.items():
            weight = float(row[column])
            if weight == 0:
                continue
            if not math.isfinite(weight) or weight < 0 or name not in coordinates:
                raise ValueError(f'Invalid {gene} observable member {name}')
            volume = volumes[locations[name]]
            if not math.isfinite(volume) or volume <= 0:
                raise ValueError(f'Invalid compartment volume for {name}')
            observers[gene].append((coordinates[name], weight * volume))
    if not all(observers.values()):
        raise ValueError('Empty protein observable')
    return observers


def protein_trace(states, observers):
    """Concentrations are nM and volumes are litres, so their product is nmol."""
    output = {}
    for gene, terms in observers.items():
        amount = sum(scale * states[i] for i, scale in terms)
        if amount.ndim != 1 or not amount.size or not np.isfinite(amount).all() or amount.min() < 0:
            raise ValueError(f'Invalid whole-cell protein amount for {gene}')
        output[gene] = dict(nmol=amount.tolist(),
                            own_initial_fold=(amount / amount[0]).tolist() if amount[0] > 0 else None)
    return output
