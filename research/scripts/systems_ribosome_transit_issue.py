"""Study 713. Issue 24-hour simulations without reading any recipient protein data."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts.systems_cell_issue import digest, REPO
from scripts.systems_promoters_score import normal_pressure
from scripts.systems_proteostasis_issue import inventory
from vhcell.systems_assembly import membership
from vhcell.systems_ribosome_transit import Cell, MODES, TIMES, simulate

PLAN = '76f3bbcde289a4073a7dd92b2f1532d4384c08d7a19e53624f83d3720b49a461'
PARENT = 'fb1590c5c4ef74ff653a20d0d317e017467c17e360f29ad7bd92ddeeb83e3344'
COMPLEX = 'c3e683fd5447fc102698536ee84ebf067b3aab7b784b01bf089cb1bc1b1aaa55'
SITES = ('Boston','EMBL','Turku')
SOURCES = {
    'stability':('6697dfcbed94151f7d601daaebbb566129aabdbda92ab8c16393999033c42574','stability.npz'),
    'protein-clocks':('7e825413523fcf6421b79fd88fb86baf675e221bb1fb90b90c191dcddf97c515','priors.npz'),
    'polysomes':('1215a3340ca77e73bed1cbeb6a835f33378cb0d95977526af5fd171eb4c78669','diagnostics.npz'),
    'architecture':('1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b','architecture.npz'),
}
CODE = ('scripts/systems_cell_issue.py','scripts/systems_proteostasis_issue.py',
        'scripts/systems_promoters_score.py','src/vhcell/systems_assembly.py',
        'src/vhcell/systems_ribosome_transit.py','scripts/systems_ribosome_transit_issue.py')


def configure(architecture,lengths,loading,rna,protein,complex_status,valid):
    cds = architecture['cds_nt']
    known = architecture['valid']
    if np.any(~np.isfinite(cds[known])) or np.any(cds[known]%3) or np.any(cds[known]<=0):
        raise ValueError('Unexpected protein length')
    return Cell(length=np.where(known,cds/3.,lengths),loading=loading,
                rna_half=np.where(np.isnan(rna),240.,rna),
                protein_half=np.where(np.isnan(protein),1440.,protein),
                complex=complex_status,valid=valid)


def refine(cell,mean,weight,guard=normal_pressure,solver=simulate):
    guard()
    coarse = solver(cell,mean,weight,96)
    for count in (192,384,768,1536):
        guard()
        fine = solver(cell,mean,weight,count,keep=True)
        gap = float(np.max(np.abs(fine['protein']-coarse['protein'])))
        if gap<.001:
            return fine,gap,count
        coarse = fine
    raise ArithmeticError('Unresolved 24-hour readout')


def source_paths(root):
    paths = {}
    for tag,(pin,key) in SOURCES.items():
        folder = root/('2026-12-18-systems-'+tag)/'issued'
        files = [key,'forecast.npz'] if tag=='polysomes' else [key]
        paths.update(inventory(folder,pin,files))
    paths['complexes.json'] = root/'2026-12-07-repeat-turnover-external/features/complexes.json'
    paths['lock'] = root/'2026-12-18-systems-reliability/forecast_lock.json'
    if digest(paths['lock'])!=PARENT or digest(paths['complexes.json'])!=COMPLEX:
        raise ValueError('Wrong 668 inputs')
    record = json.loads(paths['lock'].read_bytes())
    for site in SITES:
        origin = record['forecasts'][site]
        base = paths['lock'].parent/'predict'/site
        paths[site] = inventory(base,origin['issue'],['protein.npz'])['protein.npz']
        paths[site+'_report'] = base/'issued.json'
        if digest(paths[site])!=origin['forecasts']:
            raise ValueError('Changed 668 roster')
    return paths


def inputs(paths,site):
    report = json.loads(paths[site+'_report'].read_bytes())
    if report['program']!=site or report['study']!=668:
        raise ValueError('Wrong 668 prior')
    with (np.load(paths['stability.npz']) as rna,np.load(paths['priors.npz']) as protein,
          np.load(paths['architecture.npz']) as arch,np.load(paths['diagnostics.npz']) as meta,
          np.load(paths['forecast.npz']) as axis,np.load(paths[site]) as forecast):
        genes = forecast['genes']
        for view in (rna,protein,arch,axis):
            np.testing.assert_array_equal(view['genes'],genes)
        if len(genes)!=19301 or len(set(genes))!=len(genes):
            raise ValueError('Invalid coding roster')
        family = membership(genes,np.ones(len(genes),bool),json.loads(paths['complexes.json'].read_bytes()))
        cell = configure(arch,meta['lengths'],meta['loading'],rna['rna_half_min'],
                         protein['protein_half_min'],family.getnnz(0)>0,forecast['valid'])
        return genes,cell,forecast['posterior_mean'],report['info']['weight']


def issue(dest):
    if digest(dest/'plan.md')!=PLAN:
        raise ValueError('Wrong protocol')
    paths = source_paths(dest.parent)
    record = dict(study=713,plan=PLAN,nominee=MODES[0],methods=MODES,
                  code={k:digest(REPO/k) for k in CODE},inputs={k:digest(v) for k,v in paths.items()},
                  minutes=TIMES.tolist(),sites={},files={})
    out = dest/'issued'
    out.mkdir()
    for site in SITES:
        genes,cell,mean,weight = inputs(paths,site)
        main,gap,steps = refine(cell,mean,weight)
        normal_pressure()
        rest = simulate(cell,np.zeros_like(mean),weight,steps,keep=True)
        error = max(float(abs(rest[k]-1.).max()) for k in ('supply','states'))
        if error>1.e-10:
            raise ArithmeticError('Unstable baseline')
        del rest
        info = dict(genes=len(genes),valid=int(cell.valid.sum()),weight=weight,steps=steps,
                    complex=int(cell.complex.sum()),precision=gap,rest=error,
                    moved=(np.abs(main['states']-1.).max(axis=0)>.001).sum(axis=0).tolist(),
                    modes={})
        curves = []
        for label in MODES:
            normal_pressure()
            f = main if label=='transit' else simulate(cell,mean,weight,steps,label)
            curves.append(f['protein'])
            diff = np.abs(main['protein']-f['protein'])
            info['modes'][label] = dict(balance=f['balance'],boundary=f['boundary'],
                minimum=f['minimum'],free=[float(f['supply'].min()),float(f['supply'].max())],
                shifted=int((abs(f['protein'])>.01).sum()),difference=int((diff>.001).sum()),
                max_difference=float(diff.max()))
            print(site,label,steps,f['balance'],f['boundary'],flush=True)
        path = out/(site+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,valid=cell.valid,names=np.array(MODES),
                                protein=np.array(curves),states=main['states'],supply=main['supply'],
                                minutes=TIMES)
        record['sites'][site] = info
        record['files'][path.name] = digest(path)
    path = out/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print('Issued',digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
