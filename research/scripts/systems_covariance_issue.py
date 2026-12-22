"""Issue study 635 forecasts under study 626's path and laboratory restrictions."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import sklearn

from scripts.systems_anchor_issue import auxiliary, roster
from scripts.systems_noise_issue import (LABELS, PRIOR, RNA, REPO, aligned, assay, digest,
    load_design, source_counts, validate_counts)
from scripts.systems_observer_issue import instrument_maps, reference_tables
from scripts.systems_triangulation_issue import (K, M, LAB, MANCHESTER, REFERENCE, access,
                                                 primary, split)
from vhcell.systems_covariance import NAMES, forecast
from vhcell.systems_noise import technical_variance

PLAN = '416c864220c17034500eee6dab51c2ad81362067bfca012a246ca622b53ab992'
ISSUER = 'deaa892c5950495df956fd9b1f3e379e3b55932a86c21b72d5c0bf9931e952fc'
FILES = ('docs/systems_covariance_plan.md','scripts/systems_covariance_issue.py',
         'src/vhcell/systems_covariance.py','tests/test_systems_covariance.py',
         'tests/test_systems_covariance_issue.py','scripts/systems_triangulation_issue.py',
         'src/vhcell/systems_triangulation.py','src/vhcell/systems_instrument.py',
         'scripts/systems_noise_issue.py','scripts/systems_egf_reference.py',
         'scripts/systems_transfer_issue.py','scripts/systems_anchor_issue.py',
         'scripts/systems_observer_issue.py','src/vhcell/systems_noise.py',
         'src/vhcell/systems_observer.py','src/vhcell/systems_mixture.py',
         'src/vhcell/systems_cascade.py','scripts/systems_cell_issue.py')


def project(curves,query,times,gain):
    slots = np.searchsorted(query,times)
    if np.any(slots>=len(query)) or not np.array_equal(query[slots],times):
        raise ValueError('Missing assay clock')
    return np.stack([v[:,slots]*(1 if k=='cov_unit' else gain[:,None]) for k,v in curves.items()])


def issue(folder,prefix,raw_root,receiver):
    train,held = split(receiver)
    code = {k:digest(REPO/k) for k in FILES}
    if code[FILES[0]]!=PLAN or code['scripts/systems_triangulation_issue.py']!=ISSUER:
        raise ValueError('Changed plan or source guard')
    cell = Path(str(prefix)+'-cell')/'issued'
    source = Path(str(prefix)+'-egf-reference')
    design,hashes = load_design(source,RNA)
    if {s:v['lab'] for s,v in design.items()}!=LABELS:
        raise ValueError('Unknown training acquisition')
    genes,half = roster(cell.parent,design)
    with (cell/'kinetics.csv').open() as f:
        rows = {r['gene']:float(r['delay_min']) for r in csv.DictReader(f)}
    delay = np.array([rows[g] for g in genes])
    drivers = cell/'drivers.json'
    if digest(drivers)!=json.loads((cell/'issued.json').read_bytes())['files']['drivers.json']:
        raise ValueError('Changed signal history')
    history = np.array(json.loads(drivers.read_bytes())['standard'])
    maps,_ = instrument_maps(reference_tables(Path(str(prefix)+'-metrology'),REFERENCE),genes)
    gains = {s:item['local'] for s,item in maps.items()}
    gains[M] = np.ones(len(genes))
    training = {}
    for key in train:
        if key==M:
            path = Path(str(prefix)+'-manchester')/'score_only'/(M+'.npz')
            if digest(path)!=MANCHESTER:
                raise ValueError('Manchester primary packet changed')
            with np.load(path,allow_pickle=False) as archive:
                training[key] = primary(archive,genes)
        else:
            training[key] = aligned(*assay(source,key,design[key],hashes),genes)
    technical = None
    if K in train:
        # Use the registered Kiselev-as-source branch from 604 for both eligible recipients.
        counts = source_counts(source,raw_root,genes,'Weizmann')
        validate_counts(*counts,training[K][2])
        technical = technical_variance(*counts)
    anchor,metadata = auxiliary(Path(str(prefix)+'-late-reference'),genes)
    times = {key:np.asarray([30,90,180] if key==M else design[key]['minutes']) for key in held}
    query = np.unique(np.concatenate(list(times.values())))
    curves = forecast(training,gains,anchor,query,history,delay,half,technical)
    if tuple(curves)!=NAMES or any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Changed implementation or roster')
    dest = folder/receiver
    dest.mkdir()
    outputs = {}
    for k,t in times.items():
        y = project(curves,query,t,gains[k])
        path = dest/(k+'.npz')
        payload = dict(genes=genes,minutes=t,names=NAMES,predictions=y)
        with path.open('xb') as f:
            np.savez_compressed(f,**payload)
        with np.load(path,allow_pickle=False) as f:
            for field,value in payload.items():
                np.testing.assert_array_equal(f[field],value)
        outputs[k] = digest(path)
    receipt = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                   code=code,upstream=PRIOR,models=NAMES,outputs=outputs,auxiliary=metadata,
                   references=REFERENCE,nominee='cov_transfer',count_source=K if K in train else None,
                   manchester=MANCHESTER if M in train else None,manchester_array='y' if M in train else None,
                   python=platform.python_version(),scipy=scipy.__version__,sklearn=sklearn.__version__,
                   numpy=np.__version__)
    with (dest/'issued.json').open('x') as out:
        json.dump(receipt,out,indent=2,allow_nan=False)
    print(receiver,len(genes),len(NAMES),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prefix','raw_root'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=sorted(set(LAB.values())))
    args = parser.parse_args()
    sys.addaudithook(access(**vars(args)))
    issue(**vars(args))
