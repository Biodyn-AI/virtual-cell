"""Issue a single historical destination with only its authorized source programs."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import sklearn

from scripts.systems_triangulation_issue import access as source_guard, primary, split
from scripts.systems_anchor_issue import auxiliary, roster
from scripts.systems_noise_issue import (LABELS, PRIOR, RNA, REPO, aligned, assay, digest,
    load_design, source_counts, validate_counts)
from scripts.systems_observer_issue import instrument_maps, reference_tables
from vhcell.systems_noise import technical_variance
from vhcell.systems_triangulation import K, LAB, M
from vhcell.systems_fusion import annotations, forecast

PLAN = '3ff079240389d57be1bac1b1d59b8421896e911fffdba5586221e91cdecb4fc4'
REFERENCE = '19cd2e061e296d7ee086fcedbe9d7abbec77db2fb726546931b82167cbb38eb9'
MANCHESTER = 'ba3f5b95410007dbb175b430dfc5f550a739b457026cd2ce58946fed201cb247'
FILES = ('docs/repeat_systems_fusion_plan.md','scripts/systems_fusion_issue.py',
         'src/vhcell/systems_fusion.py','tests/test_systems_fusion.py',
         'tests/test_systems_fusion_issue.py','scripts/systems_noise_issue.py',
         'scripts/systems_egf_reference.py','scripts/systems_transfer_issue.py',
         'scripts/systems_anchor_issue.py','scripts/systems_observer_issue.py',
         'src/vhcell/systems_noise.py','src/vhcell/systems_observer.py',
         'src/vhcell/systems_mixture.py','src/vhcell/systems_cascade.py','scripts/systems_cell_issue.py',
         'scripts/systems_triangulation_issue.py','src/vhcell/systems_triangulation.py',
         'src/vhcell/systems_pulse.py')


EXTRA = {
    'chromatin/issued/priors.npz':'bf13fbe0d78c53e161584415041862351eb34dcf663d34ad2db36784891df401',
    'stability/issued_v2/stability.npz':'4381cbf1a76a4ee1362edfd187101db7da97ae560b594def99ab42b1c445247e',
}


def access(prefix,raw_root,folder,receiver):
    other = source_guard(prefix,raw_root,folder,receiver)
    allowed = {os.path.abspath(prefix)+'-'+path for path in EXTRA}
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if path in allowed:
                print('Reference',path,flush=True)
                return
        other(event,args)
    return audit


def priors(prefix,genes,half):
    files = [Path(str(prefix)+'-'+path) for path in EXTRA]
    if any(digest(f)!=h for f,h in zip(files,EXTRA.values(),strict=True)):
        raise ValueError('Unregistered annotations')
    with np.load(files[0],allow_pickle=False) as chrom,np.load(files[1],allow_pickle=False) as rates:
        return annotations(chrom,rates,genes,half)


def issue(folder,prefix,raw_root,receiver):
    train,held = split(receiver)
    code = {k:digest(REPO/k) for k in FILES}
    if code[FILES[0]]!=PLAN:
        raise ValueError('Changed plan')
    cell = Path(str(prefix)+'-cell')
    source = Path(str(prefix)+'-egf-reference')
    design,hashes = load_design(source,RNA)
    if {s:v['lab'] for s,v in design.items()}!=LABELS:
        raise ValueError('Unknown training acquisition')
    genes,half = roster(cell,design)
    with (cell/'issued/kinetics.csv').open() as f:
        rows = {r['gene']:float(r['delay_min']) for r in csv.DictReader(f)}
    delay = np.array([rows[g] for g in genes])
    drivers = cell/'issued/drivers.json'
    if digest(drivers)!=json.loads((cell/'issued/issued.json').read_bytes())['files']['drivers.json']:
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
        counts = source_counts(source,raw_root,genes,'Weizmann')
        validate_counts(*counts,training[K][2])
        technical = technical_variance(*counts)
    anchor,metadata = auxiliary(Path(str(prefix)+'-late-reference'),genes)
    times = {key:np.asarray([30,90,180] if key==M else design[key]['minutes']) for key in held}
    query = np.unique(np.concatenate(list(times.values())))
    curves = forecast(training,gains,anchor,query,history,delay,half,technical,priors(prefix,genes,half))
    labels = list(curves)
    if any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Implementation changed during run')
    dest = folder/receiver
    dest.mkdir()
    outputs = {}
    for k,t in times.items():
        positions = np.searchsorted(query,t)
        y = np.stack([v[:,positions]*gains[k][:,None] for v in curves.values()])
        path = dest/(k+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,minutes=t,names=labels,predictions=y)
        with np.load(path,allow_pickle=False) as f:
            for field,value in (('genes',genes),('minutes',t),('names',labels),('predictions',y)):
                np.testing.assert_array_equal(f[field],value)
        outputs[k] = digest(path)
    receipt = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                   code=code,contexts=EXTRA,upstream=PRIOR,models=labels,outputs=outputs,auxiliary=metadata,
                   references=REFERENCE,nominee='fusion_response',count_source=K if K in train else None,
                   manchester=MANCHESTER if M in train else None,manchester_array='y' if M in train else None,
                   python=platform.python_version(),scipy=scipy.__version__,sklearn=sklearn.__version__,
                   numpy=np.__version__)
    with (dest/'issued.json').open('x') as out:
        json.dump(receipt,out,indent=2,allow_nan=False)
    print(receiver,len(genes),len(labels),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prefix','raw_root'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=sorted(set(LAB.values())))
    args = parser.parse_args()
    sys.addaudithook(access(args.prefix,args.raw_root,args.folder,args.receiver))
    issue(**vars(args))
