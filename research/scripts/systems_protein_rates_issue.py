"""Issue study 639 from a roster, matched RNA and response-independent priors."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import platform
import sys
import tarfile

import numpy as np
import scipy

from scripts.systems_translation_issue import ROOT, PINS, align_response, authenticate, digest
from vhcell.systems_protein_rates import adaptive, alternatives, partners
from vhcell.systems_proteostasis import occupancy
from vhcell.systems_translation import Clocks

PLAN = '7f63a93689022cf282d9346d8a1fceb6f23c1f3c33345ca790a84dcaa59d519f'
CODE = ('docs/systems_protein_rates_plan.md','src/vhcell/systems_protein_rates.py',
        'scripts/systems_protein_rates_issue.py','tests/test_systems_protein_rates.py',
        'tests/test_systems_protein_rates_issue.py','scripts/systems_translation_issue.py',
        'src/vhcell/systems_translation.py','src/vhcell/systems_proteostasis.py')
RULER = 'cell/sources/wellcomeopenres-3-15665-s0005.tgz'
RNA = 'late-reference/score_only/GSE282654.npz'
INPUTS = {k:PINS[k] for k in ('protein-reference/design.json','late-reference/design.json',RNA)}
INPUTS.update({
    'atlas/issued/issued.json':'76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62',
    'atlas/issued/metadata.npz':'28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264',
    RULER:'46295b02efc65eef37a53064ea870d6cbb156fede90a3b20d87b5b9c1dfeac76',
    'complexes.json':'c3e683fd5447fc102698536ee84ebf067b3aab7b784b01bf089cb1bc1b1aaa55',
})


def sources(analyses):
    paths = {name:analyses/('2026-12-18-systems-'+name) for name in INPUTS}
    paths['complexes.json'] = analyses/'2026-12-07-repeat-turnover-external/features/complexes.json'
    return paths


def guard(files,output):
    """Single-use process audit. Deny assay reads outside the explicit allowlist."""
    inputs = {os.path.abspath(p) for p in files.values()}
    allowed = inputs | {os.path.abspath(output/k) for k in ('issued.json','protein.npz')}
    allowed.update(os.path.abspath(ROOT/k) for k in CODE)
    seen=set()
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(bytes,str)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        if path in inputs and path not in seen:
            print('Source',path,flush=True)
            seen.add(path)
        if path in allowed:
            return
        if ('/score_only/' in path or path.startswith('/Volumes/EXTERNAL_USB/')
                or path.endswith(('.npz','.npy','.tsv','.csv','.json','.gz','.tgz','.h5','.parquet'))):
            raise PermissionError(path)
    return audit


def mass_vector(rows,genes,basal,demand,half):
    """Restrict the molecular-weight lookup to independent atlas ruler assignments."""
    supported = np.isfinite(basal)
    wanted = set(genes[supported])
    by_symbol = {}
    for symbol,count,weight in rows:
        if symbol in wanted:
            if symbol in by_symbol:
                raise ValueError('Ambiguous protein ruler identifier')
            by_symbol[symbol] = float(count),float(weight)
    if set(by_symbol)!=wanted:
        raise ValueError('Incomplete ruler')
    counts,weights=np.asarray([by_symbol[g] for g in genes[supported]]).T
    if (not np.array_equal(counts,basal[supported]) or not np.isfinite(weights).all()
            or np.min(weights)<=0 or np.min(counts)<=0):
        raise ValueError('Invalid copy estimates or molecular weights')
    mass = np.zeros(len(genes))
    mass[supported] = counts*weights
    overlap = supported & np.isfinite(demand)
    if not np.allclose(mass[overlap],(demand*half)[overlap],rtol=1.e-12,atol=0.):
        raise ValueError('Atlas mass and independent ruler disagree')
    return mass


def biology(files,genes):
    with tarfile.open(files[RULER]) as bundle:
        member,=bundle.getmembers()
        if not member.isfile() or member.size!=766024:
            raise ValueError('Incorrect ruler archive')
        with io.TextIOWrapper(bundle.extractfile(member)) as tab:
            rows = [(r['gene'],r['cn'],r['molecular weight']) for r in csv.DictReader(tab)]
    with np.load(files['atlas/issued/metadata.npz'],allow_pickle=False) as meta:
        names=meta['genes']
        index={g:i for i,g in enumerate(names)}
        if (len(index)!=len(names) or len(index)!=19301 or len(rows)!=12233
                or list(meta['basal_columns'])!=['rna_rpkm','footprint_rpkm','protein_copies']):
            raise ValueError('Incorrect atlas or ruler design')
        ids=np.asarray([index[g] for g in genes])
        basal=meta['basal']
        mass=mass_vector(rows,names,basal[:,2],meta['demand'],meta['protein_half_min'])[ids]
        q=occupancy(basal)[ids]
        copies=np.nan_to_num(basal[ids,2])
        clocks=Clocks(np.nan_to_num(meta['delay_min'][ids],nan=10.),
                      np.nan_to_num(meta['rna_half_min'][ids],nan=240.),
                      np.nan_to_num(meta['protein_half_min'][ids],nan=1440.),
                      np.nan_to_num(meta['demand'][ids]))
        masks=dict(modeled=meta['modeled'][ids],span_known=np.isfinite(meta['span_bp'][ids]),
                   rna_measured=np.isfinite(meta['rna_half_min'][ids]),
                   protein_measured=np.isfinite(meta['protein_half_min'][ids]),
                   demand=clocks.demand>0,mass_known=mass>0,occupancy=(basal[ids,:2]>0).all(1))
    return clocks,masks,q,mass,copies


def issue(analyses,output):
    files=sources(analyses)
    if output.exists():
        raise FileExistsError(output)
    sys.addaudithook(guard(files,output))
    paths={name:ROOT/name for name in CODE}
    code={name:digest(path) for name,path in paths.items()}
    if code[CODE[0]]!=PLAN:
        raise ValueError('Unexpected protocol digest')
    authenticate(files,INPUTS)
    design=json.loads(files['protein-reference/design.json'].read_bytes())
    genes=design['genes']
    if (set(design)!={'genes','minutes'} or design['minutes']!=[60,1440]
            or len(genes)!=7245 or genes!=sorted(set(genes))):
        raise ValueError('Incorrect protein design')
    c,masks,q,mass,copies=biology(files,genes)
    rna_design=json.loads(files['late-reference/design.json'].read_bytes())['GSE282654']
    with np.load(files[RNA],allow_pickle=False) as packet:
        rna=align_response(genes,rna_design,packet)
    valid=masks['finite_rna']=np.isfinite(rna)
    matched=masks['matched']=valid & masks['modeled']
    outside=valid & ~masks['modeled']
    if (valid.sum(),matched.sum(),outside.sum())!=(7172,2760,4412):
        raise ValueError('Historical RNA panel mismatch')
    graph=partners(genes,valid,json.loads(files['complexes.json'].read_bytes()))
    masks['partner']=graph.getnnz(1)>0
    populations=dict(design=np.ones(len(genes),bool),matched=matched,outside=outside)
    coverage={key:{k:int((v&ids).sum()) for k,v in masks.items()} for key,ids in populations.items()}
    print('Coverage',coverage,flush=True)

    inputs=rna,c,masks,q,mass,copies,graph
    bank=alternatives(*inputs)
    check=alternatives(*inputs,order=192)
    if list(bank)!=list(check) or list(bank)[-1]!='rates':
        raise ValueError('Mismatched controls')
    gaps={k:float(np.max(abs(v-check[k]))) for k,v in bank.items()}
    reference=adaptive(np.nan_to_num(rna),c,q,mass)
    gaps['adaptive']=float(np.max(abs(bank['rates']-np.where(valid,reference,0.))))
    if not np.isfinite(list(gaps.values())).all() or max(gaps.values())>1.e-7:
        raise ArithmeticError(f'Integral failed {gaps}')
    print('Maximum quadrature difference',max(gaps.values()),'adaptive',gaps['adaptive'],flush=True)
    predictions=np.stack(list(bank.values()))[:,:,None]
    if (predictions.shape!=(59,7245,1) or not np.isfinite(predictions).all()
            or np.any(predictions[:,~valid])):
        raise ValueError('Malformed forecasts')
    authenticate(files,INPUTS)
    authenticate(paths,code)
    output.mkdir()
    target=output/'protein.npz'
    packet=dict(genes=np.asarray(genes),minutes=np.array([1440]),names=np.asarray(list(bank)),
                predictions=predictions,**masks)
    with target.open('xb') as f:
        np.savez_compressed(f,**packet)
    with np.load(target,allow_pickle=False) as saved:
        if set(saved.files)!=set(packet) or any(not np.array_equal(saved[k],v) for k,v in packet.items()):
            raise IOError('Saved prediction mismatch')
    receipt=dict(study=639,nominee='rates',conditional_rna='GSE282654',minutes=[1440],
                 methods=list(bank),files={target.name:digest(target)},coverage=coverage,
                 code=code,inputs=INPUTS,quadrature_gaps=gaps,partner_links=int(graph.nnz),
                 python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    with (output/'issued.json').open('x') as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False)
    print('Predictions',receipt['files'][target.name])
    print('Issued',digest(output/'issued.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analyses',type=Path)
    parser.add_argument('output',type=Path)
    issue(**vars(parser.parse_args()))
