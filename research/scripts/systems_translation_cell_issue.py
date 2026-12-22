"""Study 726. One feedback-coupled cell, with every coordinate retained."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts import systems_site_cell_issue as old
from scripts.systems_promoters_issue import digest, resources, REPO, CLOCKS
from vhcell.systems_translation_cell import MODES, degrees, integrate, movement

PLAN = 'e8b87fafc966f55eb61cfb4e904277b6dcae2e561f899085e7b9f7c7cdb6b48b'
REFERENCE = {
    'architecture':'83bba13c4c9f09812927dec8c16caecec55d364e305c6e89c1d1b65a71a48a0f',
    'polysomes':'6b8afb397464fbc772e32bf6051ed120e0b8a5a10c036fc71d81b4f25b8be5ac',
    'response-clock':'6ec1440e370d3f7606440ee86db9ae63faf960425faa0c04e14827c18af16adc'}
CODE = (*old.STAMPS,'src/vhcell/systems_ribosome_transit.py',
        'src/vhcell/systems_translation_cell.py','scripts/systems_translation_cell_issue.py',
        'tests/test_systems_translation_cell.py','tests/test_systems_translation_cell_issue.py',
        'tests/test_systems_site_cell.py')


def parameters(arch,lengths,clocks,mode):
    known = arch['valid']
    cds = arch['cds_nt']
    if (known.dtype!=bool or (cds[known]%3).any() or (cds[known]<=0).any()
            or not np.isfinite(cds[known]).all()):
        raise ValueError('Invalid coding sequence length')
    length = np.where(known,cds/3.,lengths)
    if mode=='equal_length':
        length = np.full_like(length,np.median(length))
    half = np.exp2(clocks['location'])
    if mode=='shuffle':
        half = half[clocks['order']]
    if mode=='uncalibrated':
        half = clocks['original']
    if mode=='constant':
        half = np.full_like(half,1440.)
    return length,half


def validate(y,bounds,baseline,expected,forced,mode):
    small,large = (movement(y,forced,t) for t in (.001,.01))
    gap = {k:float(abs(v-baseline[k]).max()) for k,v in y.items()}
    if (small['coordinates']!=expected or large['coordinates']!=expected
            or bounds['minimum']<=0. or bounds['free_min']<=0.
            or (mode!='no_competition' and bounds['mass']>1.e-9)):
        raise ArithmeticError('Invalid simulation or inconsistent coordinate count')
    if mode=='zero' and max(float(abs(z).max()) for z in y.values())>1.e-10:
        raise ArithmeticError('Equilibrium drift')
    if mode=='half_step' and max(gap['rna'],gap['protein'])>=.001:
        raise ArithmeticError('Insufficient resolution')
    return dict(small=small,large=large,gap=gap,**bounds)


def record(path,doc):
    with path.open('x') as out:
        json.dump(doc,out,indent=2,allow_nan=False)
        out.write('\n')
    print(path.name,digest(path),flush=True)


def issue(dest,native,table,*paths):
    roots = dict(zip(old.BANK,paths,strict=True))
    folder = dest/'issued'
    sources = [roots[k]/'issued'/name for k,(_, *names) in old.BANK.items()
               for name in ('issued.json',*names)]
    added = {k:dest.parent/('2026-12-18-systems-'+k)/'issued'/name for k,name in zip(
        REFERENCE,('architecture.npz','diagnostics.npz','clocks.npz'),strict=True)}
    outputs = [folder/(k+'.npz') for k in MODES]
    sys.addaudithook(old.sites.audit([*sources,native/'tight.npz',native/'issued.json',table,
        *added.values(),*outputs,folder/'issued.json',folder/'primary.json',dest/'plan.md']))
    if digest(dest/'plan.md')!=PLAN or {k:digest(v) for k,v in added.items()}!=REFERENCE:
        raise ValueError('Changed plan or biological evidence')
    note = dict(plan=PLAN,study=726,name='coupled',inputs={k:v[0] for k,v in old.BANK.items()},
                native=old.GROSS,complexes=old.rates.INPUTS['complexes.json'],minutes=CLOCKS,
                reference=REFERENCE,code={k:digest(REPO/k) for k in CODE},modes={},files={})
    meta,layers,chrom,stable,turnover,driver,links,graph,classes,signal,forced = old.read(roots,native,table)
    with np.load(added['architecture']) as f,np.load(added['polysomes']) as p,np.load(added['response-clock']) as g:
        arch = {k:f[k] for k in ('valid','cds_nt')}
        clocks = {k:g[k] for k in ('location','order','original')}
        lengths,loading = p['lengths'],p['loading']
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
        model = net,switch,circuit,graph['substrate_gene'],links,length,loading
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
