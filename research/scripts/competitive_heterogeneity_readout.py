"""Read validated H1 single-cell population summaries on their registered gene panel."""

import hashlib

import numpy as np
from competitive_crispri import load
from competitive_heterogeneity import ENDPOINTS


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Cell-distribution bank differs from the evaluated version')


def read(bank, results, target, requested):
    broad = load(results / 'competitive_heterogeneity_frozen.json.gz')
    direct = load(results / 'competitive_heterogeneity_direct_frozen.json.gz')
    all_targets = set(load(results / 'competitive_crispri_genome_frozen.json.gz')['targets'])
    if target not in broad['targets']:
        raise ValueError('The cell-distribution model requires one of the 100 held H1 interventions')
    path = bank / 'cell_distribution_bank.npz'
    verify(path, broad['sha256'])
    with np.load(path) as stored:
        target_index = stored['targets'].tolist().index(target)
        genes = stored['genes'].tolist()
        forecast = stored['unchanged'][target_index]
    own = bank / 'direct_distribution_bank.npz'
    verify(own, direct['sha256'])
    with np.load(own) as stored:
        own_index = stored['targets'].tolist().index(target)
        direct_values = stored[direct['selected']][own_index]
    positions = {g: i for i, g in enumerate(genes)}
    eligible = [
        g
        for g in (genes if requested is None else requested)
        if g in positions and (g == target or g not in all_targets)
    ]
    values = {}
    for gene in eligible:
        arr = direct_values if gene == target else forecast[:, positions[gene]]
        values[gene] = dict(zip(ENDPOINTS, (float(n) for n in arr)))
    return dict(
        direct_method=direct['selected'],
        downstream_method='unchanged training control',
        downstream_registered_genes=sum(g not in all_targets for g in genes),
        values=values,
        high_fraction_threshold='training control mean plus one standard deviation in log-expression units',
    )
