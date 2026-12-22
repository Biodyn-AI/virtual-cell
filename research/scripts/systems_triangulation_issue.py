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

from scripts.systems_anchor_issue import auxiliary, roster
from scripts.systems_noise_issue import (LABELS, PRIOR, RNA, REPO, aligned, assay, digest,
    load_design, reader, source_counts, validate_counts)
from scripts.systems_observer_issue import instrument_maps, reference_tables
from vhcell.systems_noise import technical_variance
from vhcell.systems_triangulation import K, LAB, M, forecast

PLAN = 'f315c13633d9bffcf43620ae9fe9b522c0c88869857ce3affb3dcd56afc01205'
REFERENCE = '19cd2e061e296d7ee086fcedbe9d7abbec77db2fb726546931b82167cbb38eb9'
MANCHESTER = 'ba3f5b95410007dbb175b430dfc5f550a739b457026cd2ce58946fed201cb247'
FILES = ('docs/systems_triangulation_plan.md','scripts/systems_triangulation_issue.py',
         'src/vhcell/systems_triangulation.py','tests/test_systems_triangulation.py',
         'tests/test_systems_triangulation_issue.py','scripts/systems_noise_issue.py',
         'scripts/systems_egf_reference.py','scripts/systems_transfer_issue.py',
         'scripts/systems_anchor_issue.py','scripts/systems_observer_issue.py',
         'src/vhcell/systems_noise.py','src/vhcell/systems_observer.py',
         'src/vhcell/systems_mixture.py','src/vhcell/systems_cascade.py','scripts/systems_cell_issue.py')


def split(receiver):
    if receiver not in LAB.values():
        raise ValueError('Unknown destination')
    return sorted(k for k in LAB if LAB[k]!=receiver),sorted(k for k in LAB if LAB[k]==receiver)


def access(prefix,raw_root,folder,receiver):
    """Allowlist the study files, raw data paths and own output. No bank or score inputs."""
    train,held = split(receiver)
    allowed = {'cell/issued/'+f for f in ('issued.json','kinetics.csv','drivers.json')}
    allowed.update({'egf-reference/SHA256SUMS','egf-reference/design.json','metrology/SHA256SUMS',
                    'late-reference/score_only/GSE14987.npz'})
    allowed.update('metrology/tables/'+s+'.npz' for s in ('GPL6244','GPL5188_MU','RNAseq'))
    for k in train:
        study = 'manchester' if k==M else 'egf-reference'
        allowed.add(study+'/score_only/'+k+'.npz')
    if K in train:
        allowed.add('egf-reference/mapping.json.gz')
    prefix = os.path.abspath(prefix)+'-'
    paths = {prefix+name for name in allowed}
    raw = os.path.abspath(raw_root)+'/'
    if K in train:
        paths.add(raw+reader.SOURCES['counts'][0])
    output = {os.path.abspath(folder/receiver/(s+'.npz')) for s in held}
    output.add(os.path.abspath(folder/receiver/'issued.json'))
    logged = set()

    def audit(event,args):
        if event!='open' or not isinstance(args[0],(bytes,str)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        if path in output:
            return
        if path in paths:
            if path not in logged:
                logged.add(path)
                print('Source',path,flush=True)
            return
        if (path.startswith((prefix,raw,'/Volumes/EXTERNAL_USB/')) or '/score_only/' in path
                or path.endswith(('.npz','/issued.json')) or '/results/' in path
                or any(tag in path for tag in ('E-MTAB-9881','E-MTAB-5370','GSE69822_RNA-Seq_'))):
            raise PermissionError('Unauthorized study file: '+path)
    return audit


def primary(packet,genes):
    """Restrict the pre-registered Manchester source to its primary response and axes."""
    symbols,times,y = packet['genes'],packet['minutes'],packet['y']
    if (not np.array_equal(symbols,genes) or times.tolist()!=[30,90,180] or y.shape!=(len(genes),3)
            or np.isinf(y).any() or np.any(np.isfinite(y).any(1)!=np.isfinite(y).all(1))):
        raise ValueError('Inconsistent Manchester primary panel')
    return symbols,times,y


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
    curves = forecast(training,gains,anchor,query,history,delay,half,technical)
    labels = list(curves)
    if any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Implementation changed during run')
    dest = folder/receiver
    dest.mkdir()
    outputs = {}
    for k,t in times.items():
        positions = np.searchsorted(query,t)
        raw = {'tri_zero','tri_raw','tri_raw_half'}
        y = np.stack([v[:,positions]*(1 if name in raw else gains[k][:,None]) for name,v in curves.items()])
        path = dest/(k+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,minutes=t,names=labels,predictions=y)
        with np.load(path,allow_pickle=False) as f:
            for field,value in (('genes',genes),('minutes',t),('names',labels),('predictions',y)):
                np.testing.assert_array_equal(f[field],value)
        outputs[k] = digest(path)
    receipt = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                   code=code,upstream=PRIOR,models=labels,outputs=outputs,auxiliary=metadata,
                   references=REFERENCE,nominee='tri_transfer',count_source=K if K in train else None,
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
