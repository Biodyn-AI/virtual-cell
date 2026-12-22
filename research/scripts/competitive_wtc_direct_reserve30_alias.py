"""Recover one verified direct RNA feature from a former guide symbol, keeping the first test intact."""

import argparse
from pathlib import Path

import numpy as np
from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_wtc_direct_reserve30 import arrays, extend_parameters


def relabel(names, former, current):
    if former not in names or current in names:
        raise ValueError("Missing former guide or collision with existing intervention")
    return np.array([current if t == former else t for t in names])


def prepare(source, matrix, state, work):
    import h5py

    entries = work / 'identifiers'
    hgnc = load(entries / 'BEX3-HGNC.json')['response']['docs'][0]
    missing = load(entries / 'OR10J3-HGNC.json')['response']['docs'][0]
    ncbi = load(entries / 'NCBI-gene-summaries.json')['result']
    if (
        hgnc['symbol'] != 'BEX3'
        or hgnc['ensembl_gene_id'] != 'ENSG00000166681'
        or 'NGFRAP1' not in hgnc['prev_symbol']
        or ncbi['27018']['name'] != 'BEX3'
        or 'NGFRAP1' not in ncbi['27018']['otheraliases'].split(', ')
        or ncbi['441911']['name'] != missing['symbol']
        or missing['symbol'] != 'OR10J3'
    ):
        raise ValueError("Official identifier sources disagree")
    with h5py.File(matrix) as raw, np.load(source) as assignment:
        bank = raw['matrix/features']
        gex = bank['feature_type'].asstr()[:] == 'Gene Expression'
        names = bank['name'].asstr()[:][gex]
        ids = bank['id'].asstr()[:][gex]
        if list(ids[names == 'BEX3']) != ['ENSG00000166681'] or list(
            names[ids == 'ENSG00000166681']
        ) != ['BEX3']:
            raise ValueError("BEX3 does not have a unique verified GEX coordinate")
        alternate_names = {
            missing['symbol'],
            *missing.get('prev_symbol', []),
            *ncbi['441911']['otheraliases'].split(', '),
        }
        if set(names) & alternate_names or set(ids) & {missing['ensembl_gene_id'], 'ENSG00000291901'}:
            raise ValueError("OR10J3 needs a separate feature-axis review")
        outputs = {k: assignment[k] for k in assignment.files}
        outputs['targets'] = relabel(assignment['targets'].tolist(), 'NGFRAP1', 'BEX3')
        np.savez_compressed(work / state / 'assignments.npz', **outputs)
    dump(
        work / state / 'mapping.json.gz',
        dict(
            guide='NGFRAP1',
            symbol='BEX3',
            gene_id='ENSG00000166681',
            hgnc=hgnc['hgnc_id'],
            entrez=hgnc['entrez_id'],
            OR10J3_absent=True,
            missing_symbols=sorted(alternate_names),
            original_assignments=file_hash(source),
            recoded=file_hash(work / state / 'assignments.npz'),
            matrix=file_hash(matrix),
            references={p.name: file_hash(p) for p in sorted(entries.glob('*.json'))},
        ),
    )
    dump(work / 'roster.json.gz', dict(targets=['BEX3'], guide='NGFRAP1'))


def extend(parent, work):
    old = load(parent)
    names, curve = arrays(work / 'stem', 'controls')
    labels, y = arrays(work / 'stem', 'treated')
    if names != ['BEX3'] or labels != names:
        raise ValueError("Missing source BEX3 measurements")
    model, shared = extend_parameters(old['model'], names, curve, y)
    model['source_detection']['BEX3'] = dict(control=float(curve[0, -1]), treated=float(y[0]))
    model['aliases'] = {'NGFRAP1': 'BEX3'}
    previous = set(old['targets'])
    if any(
        model[k][t] != old['model'][k][t]
        for k in ('source_detection', 'target_rates', 'target_ratios')
        for t in previous
    ):
        raise ValueError("A preceding target was changed")
    dump(
        work / 'expanded.json.gz',
        dict(
            model=model,
            previous=file_hash(parent),
            targets=old['targets'] + names,
            reserved=names,
            primary_reserved=old['reserved'],
            shared_fallback=old['shared_fallback'] + shared,
            unmeasured_source=[t for t in old['unmeasured_source'] if t != 'NGFRAP1'],
            calibration=old['calibration'],
            plan=file_hash(work / 'plan.md'),
            supplement=old['supplement'],
            source_controls=file_hash(work / 'stem/controls.npz'),
            source_treated=file_hash(work / 'stem/treated.npz'),
        ),
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    for name, fields in [
        ('prepare', ('source', 'matrix', 'state', 'work')),
        ('extend', ('parent', 'work')),
    ]:
        entry = sub.add_parser(name)
        for f in fields:
            entry.add_argument(f, type=str if f == 'state' else Path)
    opts = vars(cli.parse_args())
    {'prepare': prepare, 'extend': extend}[opts.pop('stage')](**opts)
