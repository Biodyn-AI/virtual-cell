"""Study 731. Run the integrated cell using direct sequence-only load estimates."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts import systems_site_cell_issue as old
from scripts.systems_promoters_issue import digest, resources, REPO, CLOCKS
from vhcell.systems_translation_cell import MODES, degrees, integrate

from scripts.systems_translation_cell_issue import (
    CODE as PREVIOUS, REFERENCE as PRIOR, parameters, validate, record,
)
from scripts.systems_polysomes_issue import lengths as canonical, PINS

PLAN = 'aff447a25c19563c8eef66f89e8191a1fbacdc7cf002539119440fc84ddc727e'
REFERENCE = {k:PRIOR[k] for k in ('architecture','response-clock')}
PUBLIC = {k:PINS[k] for k in ('hgnc','proteins')}
CODE = (*PREVIOUS,'scripts/systems_polysomes_issue.py','scripts/systems_sequence_cell_issue.py',
        'tests/test_systems_sequence_cell_issue.py')


def loading(length):
    if (length.ndim!=1 or not length.size or not np.isfinite(length).all() or np.min(length)<=0):
        raise ValueError('Invalid canonical protein length')
    return np.clip(.53*(3.*length/100.),.25,30.)


def issue(dest,native,table,*paths):
    roots = dict(zip(old.BANK,paths,strict=True))
    folder = dest/'issued'
    sources = [roots[k]/'issued'/name for k,(_, *names) in old.BANK.items()
               for name in ('issued.json',*names)]
    added = {k:dest.parent/('2026-12-18-systems-'+k)/'issued'/name for k,name in zip(
        REFERENCE,('architecture.npz','clocks.npz'),strict=True)}
    public = roots['graph']/'public'
    sequences = dict(hgnc=public/'hgnc_complete_set.txt',proteins=public/'UP000005640_reviewed.fasta')
    outputs = [folder/(k+'.npz') for k in MODES]
    sys.addaudithook(old.sites.audit([*sources,native/'tight.npz',native/'issued.json',table,
        *added.values(),*sequences.values(),*outputs,folder/'issued.json',folder/'primary.json',dest/'plan.md']))
    if digest(dest/'plan.md')!=PLAN or {k:digest(v) for k,v in added.items()}!=REFERENCE:
        raise ValueError('Changed plan or biological evidence')
    if {k:digest(v) for k,v in sequences.items()}!=PUBLIC:
        raise ValueError('Unexpected canonical catalogue')
    note = dict(plan=PLAN,study=731,public=PUBLIC,name='coupled',inputs={k:v[0] for k,v in old.BANK.items()},
                native=old.GROSS,complexes=old.rates.INPUTS['complexes.json'],minutes=CLOCKS,
                reference=REFERENCE,code={k:digest(REPO/k) for k in CODE},modes={},files={})
    meta,layers,chrom,stable,turnover,driver,links,graph,classes,signal,forced = old.read(roots,native,table)
    with sequences['hgnc'].open() as hgnc,sequences['proteins'].open() as fasta:
        lengths,known = canonical(fasta,csv.DictReader(hgnc,delimiter='\t'),meta['genes'])
    note['direct_lengths'] = int(known.sum())
    load = loading(lengths)
    with np.load(added['architecture']) as f,np.load(added['response-clock']) as g:
        arch = {k:f[k] for k in ('valid','cds_nt')}
        clocks = {k:g[k] for k in ('location','order','original')}
        for view in (f,g):
            np.testing.assert_array_equal(view['genes'],meta['genes'])
        np.testing.assert_array_equal(clocks['original'],np.nan_to_num(old.prepare_clock(meta['protein_half_min'],turnover,'coupled'),nan=1440.))
    folder.mkdir()
    for mode,path in zip(MODES,outputs,strict=True):
        resources()
        start = time.monotonic()
        print('Running',mode,flush=True)
        adjusted,_,switch,_ = old.configure(meta,chrom,stable,'full')
        length,half = parameters(arch,lengths,clocks,mode)
        adjusted['protein_half_min'] = half
        net = old.assemble(adjusted,layers,'full')
        np.testing.assert_array_equal(net.nodes,graph['nodes'])
        circuit = old.Circuit(graph,classes,signal,forced,'no_feedback' if mode=='no_site_feedback' else 'balance')
        ids = np.flatnonzero(links.getnnz(1)>0)
        model = net,switch,circuit,graph['substrate_gene'],links,length,load
        count = degrees(*model)
        if count!=272375 or len(ids)!=3454:
            raise ValueError('Unexpected cell dimensions')
        y,bounds = integrate(*model,driver,np.array(CLOCKS),mode,2 if mode=='half_step' else 1)
        if mode=='coupled':
            baseline = y
        report = validate(y,bounds,baseline,count,forced,mode)
        with path.open('xb') as f:
            np.savez_compressed(f,genes=net.genes,nodes=net.nodes,minutes=CLOCKS,
                                forced=forced,partners=ids,**y)
        note['files'][path.name] = digest(path)
        note['modes'][mode] = report
        print(mode,round(time.monotonic()-start,1),count,report['small']['changed'],
              report['gap']['protein'],bounds['mass'],flush=True)
        if mode=='coupled':
            record(folder/'primary.json',note)
        del y
    if {k:digest(REPO/k) for k in CODE}!=note['code']:
        raise ValueError('Simulation code changed')
    record(folder/'issued.json',note)


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
