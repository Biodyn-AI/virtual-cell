"""Issue one isolated laboratory transfer with immutable source and annotation checks."""
import argparse
import csv
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn

from scripts.systems_cell_issue import REPO, digest
from scripts.systems_transfer_issue import aligned, assay, load_design, split_labs, RNA
from vhcell.systems_pathways import forecasts, groups, memberships, rewire, NAMES

PLAN = '1b10c60d4af9215b43e7cbd07127259a7998bad92aa5f0a524bbddfa572a69e3'
PRIOR = 'ad6cf3144c75ec3ae899c102ecf7654a318fcce2c24c7b737813756d1366bdd3'
REACTOME = '6056fcd95dc8f09740c8bb64c2765bea1386ce91b9b19cd10bcd45d30451805c'
LABELS = {'GSE69822':'Kiselev','GSE33538':'Weizmann','GSE53405':'Weizmann'}
FILES = ('docs/systems_pathways_plan.md','src/vhcell/systems_pathways.py',
         'scripts/systems_pathways_issue.py','tests/test_systems_pathways.py',
         'tests/test_systems_pathways_issue.py','scripts/systems_transfer_issue.py',
         'scripts/systems_cell_issue.py')


def roster(prior, design):
    directory = prior/'issued'
    if digest(directory/'issued.json') != PRIOR:
        raise ValueError('Different model parent')
    receipt = json.loads((directory/'issued.json').read_text())
    if digest(directory/'kinetics.csv') != receipt['files']['kinetics.csv']:
        raise ValueError('Changed modeled gene table')
    with (directory/'kinetics.csv').open() as stream:
        symbols = {row['gene'] for row in csv.DictReader(stream)}
    genes = sorted(symbols.intersection(*(entry['genes'] for entry in design.values())))
    if len(genes) != 5618 or len(symbols) != 6486:
        raise ValueError('Different target list')
    return genes


def checked_mapping(folder, genes):
    if digest(folder/'ReactomePathways.gmt.zip') != REACTOME:
        raise ValueError('Different Reactome input')
    mapping = memberships(folder, genes)
    if (mapping.shape != (5618,1344) or mapping.nnz != 44785 or
            np.count_nonzero(mapping.getnnz(axis=1)) != 4445):
        raise ValueError('Incorrect membership projection')
    return mapping


def coverage(mapping):
    """Report how many genes have qualifying members after applying disjoint groups."""
    folds = groups(mapping.shape[0])
    rewired = rewire(mapping,folds)
    np.testing.assert_array_equal(mapping.getnnz(axis=1),rewired.getnnz(axis=1))
    records = []
    for group in range(4):
        rows = folds==group
        np.testing.assert_array_equal(mapping[rows].sum(axis=0),rewired[rows].sum(axis=0))
        left, right = (mapping[folds==(group+k)%4].getnnz(axis=0) for k in (2,3))
        eligible = (left>=2) & (right>=2)
        panel = mapping[rows][:,eligible]
        records.append(dict(group=group,genes=int(rows.sum()),events=int(eligible.sum()),
                            supported=int(np.count_nonzero(panel.getnnz(axis=1))),
                            altered=int(np.count_nonzero((mapping[rows]!=rewired[rows]).getnnz(axis=1)))))
    return records


def issue(folder, prior, pathway, sources, receiver):
    if receiver not in LABELS.values():
        raise ValueError('Unknown receiver')
    code = {name:digest(REPO/name) for name in FILES}
    if code[FILES[0]] != PLAN:
        raise ValueError('Changed plan')
    design,hashes = load_design(sources,RNA)
    labs = {key:entry['lab'] for key,entry in design.items()}
    if labs != LABELS:
        raise ValueError('Unexpected design')
    train,held = split_labs(receiver,labs)
    query = np.unique(np.concatenate([design[k]['minutes'] for k in held]))
    genes = roster(prior, design)
    mapping = checked_mapping(pathway, genes)
    evidence = coverage(mapping)
    training = [aligned(*assay(sources,k,design[k],hashes),genes) for k in train]
    estimates = forecasts(training,genes,query,mapping)
    if tuple(estimates)!=NAMES or not all(v.shape==(len(genes),len(query)) and np.isfinite(v).all()
                                          for v in estimates.values()):
        raise ArithmeticError('Incomplete outputs')
    if any(digest(REPO/name)!=pin for name,pin in code.items()):
        raise ValueError('Program changed during estimation')
    dest = folder/receiver
    dest.mkdir()
    outputs = {}
    for series in held:
        columns = np.searchsorted(query, design[series]['minutes'])
        values = np.stack([estimate[:,columns] for estimate in estimates.values()])
        path = dest/(series+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,minutes=query[columns],names=NAMES,predictions=values)
        with np.load(path,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['genes'],genes)
            np.testing.assert_array_equal(saved['minutes'],design[series]['minutes'])
            np.testing.assert_array_equal(saved['predictions'],values)
        outputs[series] = digest(path)
    report = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                  code=code,upstream=PRIOR,models=list(estimates),outputs=outputs,
                  reactome=REACTOME,coverage=evidence,python=platform.python_version(),
                  scipy=scipy.__version__,sklearn=sklearn.__version__,
                  numpy=np.__version__,nominee='path_consensus')
    with (dest/'issued.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(receiver,len(estimates),len(genes),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prior','pathway','sources'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=('Kiselev','Weizmann'))
    issue(**vars(parser.parse_args()))
