"""Issue one isolated laboratory transfer using only approved training programs."""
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
from vhcell.systems_anchor import forecasts, NAMES

PLAN = '199bc4fa490cf4a0ed2818a9ffe30510d0cb72beb8b996c0601b0e05bce6a8c1'
PRIOR = 'ad6cf3144c75ec3ae899c102ecf7654a318fcce2c24c7b737813756d1366bdd3'
WOLFER = '6e4309e277ad4cdc1df4c8854eecf4dbadd98376969f338e31fc249ca9fc1ec3'
LABELS = {'GSE69822':'Kiselev','GSE33538':'Weizmann','GSE53405':'Weizmann'}
FILES = ('docs/systems_anchor_plan.md','src/vhcell/systems_anchor.py',
         'scripts/systems_anchor_issue.py','tests/test_systems_anchor.py',
         'tests/test_systems_anchor_issue.py','scripts/systems_transfer_issue.py',
         'scripts/systems_cell_issue.py')


def roster(prior, design):
    directory = prior/'issued'
    if digest(directory/'issued.json') != PRIOR:
        raise ValueError('Different model parent')
    receipt = json.loads((directory/'issued.json').read_text())
    if digest(directory/'kinetics.csv') != receipt['files']['kinetics.csv']:
        raise ValueError('Changed modeled gene table')
    with (directory/'kinetics.csv').open() as stream:
        half = {row['gene']:float(row['rna_half_min']) for row in csv.DictReader(stream)}
    genes = sorted(set(half).intersection(*(entry['genes'] for entry in design.values())))
    if len(genes) != 5618 or len(half) != 6486:
        raise ValueError('Different target list')
    return genes, np.array([half[g] for g in genes])


def match(symbols, values, genes):
    if (len(set(symbols))!=len(symbols) or values.shape!=(len(symbols),1)
            or len(set(genes))!=len(genes)):
        raise ValueError('Invalid Wolfer mapping')
    index = dict(zip(symbols,values[:,0]))
    return np.array([index.get(g,np.nan) for g in genes],dtype=float)


def auxiliary(folder, genes):
    # The exact auxiliary file hash suffices. No other study 602 material is opened.
    path = folder/'score_only/GSE14987.npz'
    if digest(path)!=WOLFER:
        raise ValueError('Changed Wolfer assay')
    with np.load(path,allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['minutes'],[120])
        np.testing.assert_array_equal(archive['valid'],np.isfinite(archive['log2fc']))
        if len(archive['genes'])!=18303 or archive['valid'].sum()!=18303:
            raise ValueError('Incorrect Wolfer coverage')
        values = match(archive['genes'],archive['log2fc'],genes)
    metadata = dict(series='GSE14987',lab='Wolfer',minute=120,egf_ng_ml=50,sha256=WOLFER,
                    aligned_finite=int(np.isfinite(values).sum()))
    return values,metadata


def issue(folder, prior, extra, sources, receiver):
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
    genes,half = roster(prior,design)
    anchor,metadata = auxiliary(extra,genes)
    training = [aligned(*assay(sources,k,design[k],hashes),genes) for k in train]
    estimates = forecasts(training,genes,query,half,anchor)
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
                  auxiliary=metadata,python=platform.python_version(),scipy=scipy.__version__,
                  sklearn=sklearn.__version__,numpy=np.__version__,nominee='anchor_transport')
    with (dest/'issued.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(receiver,len(estimates),len(genes),metadata['aligned_finite'],digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prior','extra','sources'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=('Kiselev','Weizmann'))
    issue(**vars(parser.parse_args()))
