"""Issue one excluded-program forecast using registered regulator and assay evidence."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

from scripts.systems_anchor_issue import auxiliary, roster
from scripts.systems_modules_issue import EVIDENCE_PIN, graph_inputs
from scripts.systems_noise_issue import (LABELS, PRIOR, RNA, REPO, aligned, assay, digest,
    load_design, reader, source_counts, validate_counts)
from scripts.systems_observer_issue import instrument_maps, reference_tables
from vhcell.systems_noise import technical_variance
from vhcell.systems_regulons import NAMES, predict

PLAN = 'e91c423cd89acf003e33b93cac2b0a809427ae7eaf5d4b846b76e8116b291241'
REFERENCE = '19cd2e061e296d7ee086fcedbe9d7abbec77db2fb726546931b82167cbb38eb9'
MANCHESTER = 'E-MTAB-9881'
MANPIN = 'ba3f5b95410007dbb175b430dfc5f550a739b457026cd2ce58946fed201cb247'
PROGRAMS = {**LABELS,MANCHESTER:'Manchester'}
FILES = ('docs/systems_regulons_plan.md','src/vhcell/systems_regulons.py',
         'scripts/systems_regulons_issue.py','tests/test_systems_regulons.py',
         'tests/test_systems_regulons_issue.py','scripts/systems_modules_issue.py',
         'src/vhcell/systems_modules.py','src/vhcell/systems_regulation.py',
         'src/vhcell/systems_instrument.py','scripts/systems_noise_issue.py',
         'scripts/systems_egf_reference.py','scripts/systems_transfer_issue.py',
         'scripts/systems_anchor_issue.py','scripts/systems_observer_issue.py',
         'src/vhcell/systems_noise.py','src/vhcell/systems_observer.py',
         'src/vhcell/systems_mixture.py','scripts/systems_cell_issue.py')


def split(receiver):
    if receiver not in PROGRAMS.values():
        raise ValueError('Unknown receiver')
    return (sorted(k for k in PROGRAMS if PROGRAMS[k]!=receiver),
            sorted(k for k in PROGRAMS if PROGRAMS[k]==receiver))


def access(source,extra,man,reference,raw_root,receiver,cell=None,folder=None):
    """Allow only the nominated source paths and today's issue to this process."""
    train,held = split(receiver)
    roots = [source,extra,man,reference]
    paths = [source/'SHA256SUMS',source/'design.json',reference/'SHA256SUMS',
             extra/'score_only/GSE14987.npz']
    paths.extend(reference/'tables'/(k+'.npz') for k in ('RNAseq','GPL6244','GPL5188_MU'))
    paths.extend((man if k==MANCHESTER else source)/'score_only'/(k+'.npz') for k in train)
    if cell is not None:
        roots.append(cell)
        paths.extend(cell/'issued'/k for k in ('issued.json','kinetics.csv'))
        paths.extend(cell/'sources'/k for k in ('hgnc_complete_set.txt','signaling.tsv','collectri.tsv'))
    if raw_root is not None:
        roots.append(raw_root)
        if 'GSE69822' in train:
            paths.extend([source/'mapping.json.gz',raw_root/reader.SOURCES['counts'][0]])
    allowed = {os.path.abspath(p) for p in paths}
    output = set()
    if folder is not None:
        output = {os.path.abspath(folder/receiver/(s+'.npz')) for s in held}
        output.add(os.path.abspath(folder/receiver/'issued.json'))
    prefixes = tuple(os.path.abspath(p)+'/' for p in roots)+('/Volumes/EXTERNAL_USB/',)
    logged = set()
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(bytes,str)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        if path in output:
            return
        if path in allowed:
            if path not in logged:
                logged.add(path)
                print('Source',path,flush=True)
            return
        if (path.startswith(prefixes) or path.endswith(('.npz','/issued.json')) or any(
                tag in path for tag in ('/score_only/','/results/','E-MTAB-9881','E-MTAB-5370',
                                       'GSE69822_RNA-Seq_','/2026-11-19-gupta-nuclear/'))):
            raise PermissionError('Blocked ineligible input '+path)
    return audit


def manchester(man,genes):
    path = man/'score_only'/(MANCHESTER+'.npz')
    if digest(path)!=MANPIN:
        raise ValueError('Manchester primary parent changed')
    with np.load(path,allow_pickle=False) as archive:
        symbols,times,y = archive['genes'],archive['minutes'],archive['y']
    if (not np.array_equal(symbols,genes) or times.tolist()!=[30,90,180] or y.shape!=(len(genes),3)
            or np.isinf(y).any() or np.any(np.isfinite(y).any(1)!=np.isfinite(y).all(1))):
        raise ValueError('Invalid Manchester primary observations')
    return symbols,times,y


def issue(folder,cell,source,extra,man,reference,receiver,raw_root=None):
    train,held = split(receiver)
    if ('GSE69822' in train)!=(raw_root is not None):
        raise ValueError('Unexpected count permission')
    code = {k:digest(REPO/k) for k in FILES}
    if code[FILES[0]]!=PLAN or code['src/vhcell/systems_regulation.py']!=EVIDENCE_PIN:
        raise ValueError('Protocol or evidence compiler changed')
    design,hashes = load_design(source,RNA)
    if {k:v['lab'] for k,v in design.items()}!=LABELS:
        raise ValueError('Changed laboratory assignments')
    genes,half = roster(cell,design)
    evidence,graph = graph_inputs(cell)
    maps,_ = instrument_maps(reference_tables(reference,REFERENCE),genes)
    gains = {k:v['local'] for k,v in maps.items()}
    gains[MANCHESTER] = np.ones(len(genes))
    training = {}
    for k in train:
        if k==MANCHESTER:
            training[k] = manchester(man,genes)
        else:
            training[k] = aligned(*assay(source,k,design[k],hashes),genes)
    technical = None
    if 'GSE69822' in train:
        # The 604 selector names the Kiselev-as-source branch by its original destination.
        counts = source_counts(source,raw_root,genes,'Weizmann')
        validate_counts(*counts,training['GSE69822'][2])
        technical = technical_variance(*counts)
    anchor,metadata = auxiliary(extra,genes)
    programs = [[(training[k][1],training[k][2],gains[k],technical if k=='GSE69822' else None)
                 for k in train if PROGRAMS[k]==lab] for lab in sorted({PROGRAMS[k] for k in train})]
    times = {k:np.asarray([30,90,180] if k==MANCHESTER else design[k]['minutes']) for k in held}
    query = np.unique(np.concatenate(list(times.values())))
    estimates = predict(programs,genes,query,half,anchor,evidence)
    if any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Implementation changed during estimation')
    dest = folder/receiver
    dest.mkdir()
    outputs = {}
    for k,t in times.items():
        positions = np.searchsorted(query,t)
        forecasts = np.stack([estimates[name][:,positions] for name in NAMES])*gains[k][None,:,None]
        path = dest/(k+'.npz')
        payload = dict(genes=genes,minutes=t,names=NAMES,predictions=forecasts)
        with path.open('xb') as f:
            np.savez_compressed(f,**payload)
        with np.load(path,allow_pickle=False) as f:
            for field,value in payload.items():
                np.testing.assert_array_equal(f[field],value)
        outputs[k] = digest(path)
    receipt = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                   code=code,upstream=PRIOR,models=NAMES,outputs=outputs,auxiliary=metadata,
                   references=REFERENCE,nominee='reg_response',graph=graph,
                   count_source='GSE69822' if raw_root else None,
                   manchester=MANPIN if MANCHESTER in train else None,
                   manchester_array='y' if MANCHESTER in train else None,
                   python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__)
    with (dest/'issued.json').open('x') as out:
        json.dump(receipt,out,indent=2,allow_nan=False)
    print(receiver,len(genes),len(NAMES),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','cell','source','extra','man','reference'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=sorted(set(PROGRAMS.values())))
    parser.add_argument('--raw-root',type=Path)
    args = parser.parse_args()
    sys.addaudithook(access(**vars(args)))
    issue(**vars(args))
