"""Issue one isolated laboratory transfer with nonlinear independent sensor calibration."""
import argparse
import csv
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from scripts import systems_egf_reference as reader
from scripts.systems_cell_issue import REPO, digest
from scripts.systems_noise_issue import (LABELS, PRIOR, RNA, aligned, assay, load_design,
                                         source_counts, split_labs, validate_counts)
from vhcell.systems_instrument import forecasts, sensor, NAMES
from vhcell.systems_noise import technical_variance

PLAN = '1bbce1bddb2b6826eb2ed23a2de045d098487ab8629ad534dba2b7753d70af68'
STANDARDS = '19cd2e061e296d7ee086fcedbe9d7abbec77db2fb726546931b82167cbb38eb9'
REFERENCE = ('GPL6244','GPL5188_MU','RNAseq')
FILES = ('docs/systems_instrument_plan.md','src/vhcell/systems_instrument.py',
         'scripts/systems_instrument_issue.py','tests/test_systems_instrument.py',
         'tests/test_systems_instrument_issue.py','src/vhcell/systems_observer.py',
         'src/vhcell/systems_noise.py','src/vhcell/systems_mixture.py',
         'scripts/systems_noise_issue.py','scripts/systems_transfer_issue.py',
         'scripts/systems_cell_issue.py','scripts/systems_egf_reference.py')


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


def reference_tables(folder):
    inventory = folder/'SHA256SUMS'
    if digest(inventory)!=STANDARDS:
        raise ValueError('Unexpected reference snapshot')
    hashes = {k:v for v,k in (r.split('  ',1) for r in inventory.read_text().splitlines())}
    packets = {}
    for key in REFERENCE:
        name = 'tables/'+key+'.npz'
        if digest(folder/name)!=hashes[name]:
            raise ValueError('Changed reference table')
        with np.load(folder/name,allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['groups'],['universal','brain'])
            packets[key] = {k:archive[k] for k in ('genes','hgnc_id','log2fc','log2_mean',
                                                   'technical_var','stable_support')}
    return packets


def issue(folder, prior, sources, receiver, reference, raw_root=None):
    if receiver not in LABELS.values() or (receiver=='Kiselev')!=(raw_root is None):
        raise ValueError('Invalid training inputs')
    code = {name:digest(REPO/name) for name in FILES}
    if code[FILES[0]] != PLAN:
        raise ValueError('Changed plan')
    design,hashes = load_design(sources,RNA)
    labs = {key:entry['lab'] for key,entry in design.items()}
    if labs != LABELS:
        raise ValueError('Unexpected design')
    train,held = split_labs(receiver,labs)
    query = {key:np.asarray(design[key]['minutes']) for key in held}
    genes,half = roster(prior,design)
    packets = reference_tables(reference)
    maps,report = {'GSE69822':None},{}
    for key,technology in [('GSE33538','GPL6244'),('GSE53405','GPL5188_MU')]:
        maps[key],report[technology] = sensor(packets['RNAseq'],packets[technology],genes)
        print(technology,report[technology]['training'],report[technology]['errors'],flush=True)
    training = {key:aligned(*assay(sources,key,design[key],hashes),genes) for key in train}
    counts = source_counts(sources,raw_root,genes,receiver)
    technical,count_sha = None,None
    if counts is not None:
        if train!=['GSE69822']:
            raise ValueError('Invalid count source')
        validate_counts(*counts,training['GSE69822'][2])
        technical = technical_variance(*counts)
        count_sha = reader.SOURCES['counts'][1]
    estimates = forecasts(training,query,genes,half,maps,technical)
    if any(digest(REPO/name)!=pin for name,pin in code.items()):
        raise ValueError('Program changed during estimation')
    dest = folder/receiver
    dest.mkdir()
    with (dest/'sensors.npz').open('xb') as f:
        np.savez_compressed(f,genes=genes,**{k+'_'+term:value for k,s in maps.items()
                                            if s is not None for term,value in s.items()})
    outputs = {}
    for series,t in query.items():
        values = np.stack([estimates[series][name] for name in NAMES])
        if (tuple(estimates[series])!=NAMES or values.shape!=(len(NAMES),len(genes),len(t))
                or not np.isfinite(values).all()):
            raise ArithmeticError('Incomplete outputs')
        path = dest/(series+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,minutes=t,names=NAMES,predictions=values)
        with np.load(path,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['genes'],genes)
            np.testing.assert_array_equal(saved['minutes'],t)
            np.testing.assert_array_equal(saved['predictions'],values)
        outputs[series] = digest(path)
    record = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                  code=code,upstream=PRIOR,models=list(NAMES),outputs=outputs,
                  counts_sha256=count_sha,references=STANDARDS,calibration=report,
                  sensors=digest(dest/'sensors.npz'),python=platform.python_version(),
                  scipy=scipy.__version__,numpy=np.__version__,nominee='instrument')
    with (dest/'issued.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
    print(receiver,len(NAMES),len(genes),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prior','sources'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=('Kiselev','Weizmann'))
    parser.add_argument('reference',type=Path)
    parser.add_argument('--raw-root',type=Path)
    issue(**vars(parser.parse_args()))
