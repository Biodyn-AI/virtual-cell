"""1022. Simulate transcriptional pausing on the same input budget as 731."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from scripts import systems_sequence_cell_issue as previous
from scripts import systems_site_cell_issue as old
from scripts.systems_promoters_issue import digest, CLOCKS, resources
from scripts.systems_division_history import save
from vhcell.systems_translation_cell import degrees, movement
from vhcell.systems_pause import MODES, integrate, travel_minutes

ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses')
HOME = ROOT/'2026-12-19-systems-pause'
PLAN = '490257f4d5a456c4af060e8f504c699b21c493e642eb0dd1abd362dc358e2d61'
PRIOR = 'd59546f276d904d621c40a05de15e8fb07ce0a4c288308a822500ce64b22cc36'
COUNT = 368880


def folder(name):
    return ROOT/('2026-12-18-systems-'+name)


def freeze(pin):
    if not __debug__ or digest(HOME/'frozen.sha256')!=pin:
        raise ValueError('Check the frozen code and enable Python assertions')
    for line in (HOME/'frozen.sha256').read_text().splitlines():
        sha,path = line.split('  ')
        assert digest(HOME/path)==sha==digest(Path(path).relative_to('repo'))
    assert digest(Path('docs/systems_pause_plan.md'))==PLAN
    receipt = folder('sequence-cell')/'issued/issued.json'
    assert digest(receipt)==PRIOR
    record = json.loads(receipt.read_bytes())
    for name,pin in record['code'].items():
        assert digest(Path(name))==pin, name
    return record


def simulate(pin,modes):
    prior = freeze(pin)
    assert len(set(modes))==len(modes) and set(modes)<=set(MODES)
    roots = dict(zip(old.BANK,map(folder,('atlas','phosphosites','site-reference','stability',
                                          'chromatin','protein-clocks')),strict=True))
    paths = [roots[k]/'issued'/f for k,(_, *names) in old.BANK.items() for f in ('issued.json',*names)]
    native = folder('site-model')/'replay/Gross'
    table = ROOT/'2026-12-07-repeat-turnover-external/features/complexes.json'
    added = {'architecture':folder('architecture')/'issued/architecture.npz',
             'response-clock':folder('response-clock')/'issued/clocks.npz'}
    public = roots['graph']/'public'
    seq = dict(hgnc=public/'hgnc_complete_set.txt',proteins=public/'UP000005640_reviewed.fasta')
    outputs = [HOME/'issued'/(k+suffix) for k in modes for suffix in ('.npz','.json')]
    sys.addaudithook(old.sites.audit([*paths,native/'tight.npz',native/'issued.json',table,
                                     *added.values(),*seq.values(),*outputs]))
    for sources,pins in [(added,previous.REFERENCE),(seq,previous.PUBLIC)]:
        assert {k:digest(path) for k,path in sources.items()}==pins
    meta,layers,chrom,stable,turnover,driver,links,graph,classes,signal,forced = old.read(roots,native,table)
    with seq['hgnc'].open() as hgnc,seq['proteins'].open() as fasta:
        lengths,known = previous.canonical(fasta,csv.DictReader(hgnc,delimiter='\t'),meta['genes'])
    assert int(known.sum())==prior['direct_lengths']
    with np.load(added['architecture']) as f,np.load(added['response-clock']) as g:
        arch = {k:f[k] for k in ('valid','cds_nt','genomic_span_nt')}
        clocks = {k:g[k] for k in ('location','order','original')}
        for view in (f,g):
            np.testing.assert_equal(view['genes'],meta['genes'])
    assert arch['valid'].sum()==18967
    length,half = previous.parameters(arch,lengths,clocks,'coupled')
    adjusted,_,switch,_ = old.configure(meta,chrom,stable,'full')
    adjusted['protein_half_min'] = half
    net = old.assemble(adjusted,layers,'full')
    np.testing.assert_equal(net.nodes,graph['nodes'])
    circuit = old.Circuit(graph,classes,signal,forced,'balance')
    ids = np.flatnonzero(links.getnnz(1)>0)
    model = net,switch,circuit,graph['substrate_gene'],links,length,previous.loading(lengths)
    assert degrees(*model)+5*len(net.genes)==COUNT
    for mode in modes:
        resources()
        start = time.monotonic()
        print('Running',mode,flush=True)
        travel = travel_minutes(arch['genomic_span_nt'],arch['valid'],mode)
        y,bounds = integrate(*model,driver,np.array(CLOCKS),travel,mode,2 if mode=='half_step' else 1)
        assert bounds['mass']<1.e-9 and bounds['minimum']>0 and bounds['free_min']>0
        changes = {str(t):movement(y,forced,t) for t in (.001,.01)}
        assert changes['0.001']['coordinates']==COUNT
        path = HOME/'issued'/(mode+'.npz')
        with path.open('xb') as stream:
            np.savez_compressed(stream,genes=net.genes,nodes=net.nodes,minutes=CLOCKS,
                                forced=forced,partners=ids,**y)
        note = dict(mode=mode,lock=pin,file=digest(path),bounds=bounds,changes=changes)
        save(path.with_suffix('.json'),note)
        print(mode,round(time.monotonic()-start,1),changes['0.001']['changed'],flush=True)
        del y


def collect(pin):
    previous_run = freeze(pin)
    entries,files = {},{}
    for mode in MODES:
        path = HOME/'issued'/(mode+'.npz')
        note = json.loads(path.with_suffix('.json').read_bytes())
        assert note['mode']==mode and note['lock']==pin and digest(path)==note['file']
        entries[mode],files[path.name] = note,note['file']
    base = folder('sequence-cell')/'issued/coupled.npz'
    assert digest(base)==previous_run['files']['coupled.npz']
    checks = {}
    for mode in ('legacy','zero','half_step'):
        ref = base if mode=='legacy' else HOME/'issued/coupled.npz'
        with np.load(ref) as before,np.load(HOME/'issued'/(mode+'.npz')) as after:
            errors = {}
            for key in before.files:
                if key in ('genes','nodes','minutes','forced','partners'):
                    np.testing.assert_equal(before[key],after[key])
                else:
                    target = 0. if mode=='zero' else before[key]
                    errors[key] = float(abs(after[key]-target).max())
            checks[mode] = errors
    assert max(checks['legacy'].values())<1.e-9 and max(checks['zero'].values())<1.e-10
    assert max(checks['half_step'][k] for k in ('rna','protein'))<.001
    assert freeze(pin)==previous_run
    receipt = dict(study=1022,lock=pin,prior=PRIOR,plan=PLAN,modes=entries,files=files,
                   checks=checks,states=COUNT,minutes=CLOCKS)
    print('Issued',save(HOME/'issued.json',receipt))


if __name__=='__main__':
    if len(sys.argv)>2:
        simulate(sys.argv[1],sys.argv[2:])
    else:
        collect(sys.argv[1])
