"""Issue one laboratory holdout in an isolated process with source-only observations."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from scripts import systems_egf_reference as reader
from scripts.systems_cell_issue import REPO, digest
from scripts.systems_transfer_issue import aligned, assay, load_design, split_labs, RNA
from vhcell.systems_noise import forecasts, technical_variance, NAMES

PLAN = '493d89ba6c3ab7dbf520ab110c2ebae42e4fc41596a4562dd71ecb9045a1bd08'
PRIOR = 'ad6cf3144c75ec3ae899c102ecf7654a318fcce2c24c7b737813756d1366bdd3'
ADAPTATION = '2df770f3efa7bbd663e5a5f8f2505994778244fa6400d16185022e2c53ce24ad'
LABELS = {'GSE69822':'Kiselev','GSE33538':'Weizmann','GSE53405':'Weizmann'}
FILES = ('docs/systems_noise_plan.md','src/vhcell/systems_noise.py','scripts/systems_noise_issue.py',
         'src/vhcell/systems_mixture.py','scripts/systems_egf_reference.py',
         'scripts/systems_transfer_issue.py','scripts/systems_cell_issue.py',
         'tests/test_systems_noise.py','tests/test_systems_noise_issue.py')


def source_counts(root596, raw_root, genes, receiver):
    """Only a Weizmann holdout can request Kiselev technical libraries."""
    if receiver=='Kiselev':
        return None
    if receiver!='Weizmann' or raw_root is None:
        raise ValueError('Require a Weizmann holdout for count access')
    design,hashes = load_design(root596,RNA)
    if (digest(root596/'mapping.json.gz')!=hashes['mapping.json.gz']
            or digest(REPO/'scripts/systems_egf_reference.py')!=hashes['systems_egf_reference.py']
            or design['GSE69822']['minutes']!=[15,40,90,180,300]):
        raise ValueError('Source registration mismatch')
    with gzip.open(root596/'mapping.json.gz','rt') as f:
        mapping = json.load(f)['GSE69822']
    with gzip.open(reader.source(raw_root,'counts'),'rt') as f:
        rows = csv.reader(f,strict=True)
        ids,counts = reader.count_rows(next(rows),rows,reader.WT)
    index = {mapping[key]:i for i,key in enumerate(ids) if key in mapping}
    if set(index)!=set(design['GSE69822']['genes']) or len(index)!=len(mapping):
        raise ValueError('Count identities changed')
    factors = reader.median_ratios(counts).reshape(6,3)
    raw = counts[[index[g] for g in genes]].reshape(len(genes),6,3)
    return raw,factors


def validate_counts(counts, factors, source):
    means = (counts/factors).mean(axis=2)
    normalized = np.full(means.shape,np.nan)
    np.log2(means,out=normalized,where=means>0.)
    checked = normalized[:,1:]-normalized[:,:1]
    if checked.shape!=source.shape or not np.allclose(checked,source,atol=2e-12,rtol=0,equal_nan=True):
        raise ValueError('Raw exposure factors or WT ordering do not reproduce the source')


def mechanistic_inputs(prior, stable, design, times):
    def checked(folder, pin, artifact):
        directory = folder/'issued'
        if digest(directory/'issued.json')!=pin:
            raise ValueError('Unexpected mechanistic parent')
        receipt = json.loads((directory/'issued.json').read_text())
        if digest(directory/artifact)!=receipt['files'][artifact]:
            raise ValueError('Changed mechanistic input')
        return directory/artifact

    with checked(prior,PRIOR,'kinetics.csv').open() as f:
        half = {row['gene']:float(row['rna_half_min']) for row in csv.DictReader(f)}
    genes = sorted(set(half).intersection(*(entry['genes'] for entry in design.values())))
    if len(genes)!=5618 or len(half)!=6486:
        raise ValueError('Different target list')
    with np.load(checked(stable,ADAPTATION,'full.npz'),allow_pickle=False) as f:
        index = {g:i for i,g in enumerate(f['genes'])}
        clock = {t:i for i,t in enumerate(f['minutes'])}
        if set(index)!=set(half) or len(index)!=len(f['genes']):
            raise ValueError('Different simulated gene set')
        simulated = f['rna'][np.ix_([clock[t] for t in times],[index[g] for g in genes])].T
    return genes,np.array([half[g] for g in genes]),simulated


def issue(folder, prior, stable, sources, receiver, raw_root=None):
    if receiver not in LABELS.values() or (receiver=='Kiselev' and raw_root is not None):
        raise ValueError('Do not supply an expression archive for a Kiselev holdout')
    code = {name:digest(REPO/name) for name in FILES}
    if code[FILES[0]]!=PLAN:
        raise ValueError('Changed plan')
    design,hashes = load_design(sources,RNA)
    labs = {key:entry['lab'] for key,entry in design.items()}
    if labs!=LABELS:
        raise ValueError('Different source programs')
    train,held = split_labs(receiver,labs)
    times = np.concatenate([design[k]['minutes'] for k in train])
    query = np.unique(np.concatenate([design[k]['minutes'] for k in held]))
    genes,half,native = mechanistic_inputs(prior,stable,design,times)
    training = [aligned(*assay(sources,k,design[k],hashes),genes) for k in train]
    count_input = source_counts(sources,raw_root,genes,receiver)
    count_sha = None
    technical = None
    if count_input is not None:
        if train!=['GSE69822']:
            raise ValueError('Prohibited technical reference')
        validate_counts(*count_input,training[0][2])
        technical = technical_variance(*count_input)
        count_sha = reader.SOURCES['counts'][1]
    estimates = forecasts(training,genes,query,half,native,technical)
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
                  code=code,upstream=PRIOR,stable=ADAPTATION,models=list(estimates),outputs=outputs,
                  counts_sha256=count_sha,python=platform.python_version(),scipy=scipy.__version__,
                  numpy=np.__version__,nominee='noise_eb')
    with (dest/'issued.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(receiver,len(estimates),len(genes),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prior','stable','sources'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=('Kiselev','Weizmann'))
    parser.add_argument('--raw-root',type=Path,help='596 assay-sources root for a Weizmann holdout only')
    issue(**vars(parser.parse_args()))
