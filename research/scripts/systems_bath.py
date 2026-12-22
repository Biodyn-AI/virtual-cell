"""Study 666. Shared extracellular concentrations with time-varying cell density."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

PLAN = '2e0ce97242949d722d5dc0cd230492c475f15c10b04bc280a583208be8feeb61'
REPLAY = 'f74460abe4ab67b7e528c88aff8f8a8080dcb3e6c5a024ed963cc354c44c7a06'
GRID = [('original',50000.,False),('fixed',3.,False),('shared',3.,True),
        ('small',.1,True),('low',.3,True),('one',1.,True),('ten',10.,True),
        ('thirty',30.,True),('hundred',100.,True)]


class Shared:
    """One reference cell. Only external concentration derivatives sum across cells."""
    def __init__(self,cell,external,nl,ramp):
        if not external or len(external)!=len(set(external)) or not np.isfinite(nl) or nl<=0:
            raise ValueError('Check external rows and volume')
        self.species,self.sparsity = cell.species,cell.sparsity
        self.initial_state = cell.initial_state.copy()
        self.rows = [cell.species.index(k) for k in external]
        self.scale,self.ramp,self.cell = 50000./nl,ramp,cell

    def __call__(self,t,y):
        rates = self.cell(t,y).copy()
        # Growth changes aggregate exchange. The actual medium volume stays fixed.
        density = (4/7)**max(0.,1-t/86400.) if self.ramp else 1.
        rates[self.rows] *= self.scale*density
        return rates


def sampled(fold,minutes):
    indices = [list(minutes).index(k) for k in (2,4,8,12)]
    values = fold[:,indices]
    return values[np.arange(len(values)),abs(values).argmax(1)].tolist()


def pressure():
    if sys.platform=='darwin':
        while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
            time.sleep(15)


def run(cell,external,nl,ramp,weights,tol,base):
    preparation = Shared(cell,external,nl,ramp)
    sol = base.preincubate(preparation,86400,rtol=tol,atol=1.e-14,
                           sample_seconds=np.arange(1,24)*3600)
    # The pulse starts a new time coordinate. Hold the terminal density fixed.
    post = Shared(cell,external,nl,False)
    initial = sol.y[:,-1]
    y = base.add_ligand_bolus(cell.species,initial,'E',.156)
    idx = cell.species.index('E')
    delta = np.zeros_like(y)
    delta[idx] = .156
    np.testing.assert_allclose(y-initial,delta,rtol=1.e-10,atol=1.e-13)
    times = base.schedule('Feng')
    on = base.integrate(post,y,times,tol)
    off = base.integrate(post,initial,times,tol)
    treated,control = weights@on,weights@off
    own,matched,pad = base.contrasts(treated,control)
    if min(treated.min(),control.min())<=0 or not np.isfinite(sol.y).all():
        raise ValueError('Nonpositive signal or invalid trajectory')
    return dict(prep=sol.y,hours=sol.t/3600,on=on,off=off,own=own,matched=matched,
                treated=treated,control=control,pad=pad,minutes=times)


def audit(xml,medium,base):
    from vhcell.population_projection import project_population, DORMANT_REMOVALS
    candidate,check = project_population(xml,cells=100000,medium_volume_litre=.0003)
    external = check['extracellular_species']
    if (set(external)!={'E','INS','L','H','P','F','HGF','I'}
            or check['source_extracellular_volume_litre']!=5.e-5):
        raise ValueError('Different source inventory')
    document = base.libsbml.readSBMLFromString(xml)
    model = document.getModel()
    for name in DORMANT_REMOVALS:
        p = model.getParameter(name)
        if p is None or not p.getConstant() or p.getValue()!=0:
            raise ValueError('Unexpected extracellular loss')
    print('Building source',flush=True)
    cell = base.ConcentrationRHS(xml,medium)
    print('Building independent volume projection',flush=True)
    other = base.ConcentrationRHS(candidate,medium)
    if cell.species!=other.species or len(cell.species)!=1198:
        raise ValueError('Model species order')
    np.testing.assert_allclose(cell.initial_state,other.initial_state,rtol=1.e-13,atol=1.e-19)
    fixed = Shared(cell,external,3.,False)
    errors = []
    for factor in (1.,.51,1.8):
        y = factor*cell.initial_state
        first,second = fixed(0.,y),other(0.,y)
        np.testing.assert_allclose(first,second,rtol=1.e-10,atol=1.e-15)
        errors.append(float(np.max(abs(first-second))))
    check.update(dormant=list(DORMANT_REMOVALS),derivative_max=errors)
    print('Verified derivatives',errors,flush=True)
    return cell,check


def main(root,reference):
    pressure()
    from scripts import systems_site_drivers as base
    versions = [base.libsbml.__version__,base.roadrunner.__version__,np.__version__,base.scipy.__version__]
    if versions!=['5.21.2','2.10.0','2.4.6','1.17.1'] or sys.version_info[:2]!=(3,12):
        raise ValueError('Solver environment changed')
    if (base.digest(base.REPO/'docs/repeat_systems_bath_plan.md')!=PLAN
        or base.digest(reference/'issued.json')!=REPLAY):
        raise ValueError('Plan or reference changed')
    archive = json.loads((reference/'issued.json').read_bytes())
    if base.digest(reference/'tight.npz')!=archive['files']['tight.npz']:
        raise ValueError('Replay source changed')
    paths = [*archive['code'],'src/vhcell/population_projection.py','scripts/systems_bath.py']
    code = {s:base.digest(base.REPO/s) for s in paths}
    if not archive['code'].items()<=code.items():
        raise ValueError('Base code changed')
    xml,_,volumes = base.blocks()
    cell,check = audit(xml,base.layout('Feng'),base)
    external = check['extracellular_species']
    sensors = base.pooling(cell.species,volumes)
    weights = np.stack(list(sensors.values()))
    if np.any(weights[:,[cell.species.index(k) for k in external]]):
        raise ValueError('External sensor weights require explicit volume conversion')
    target = root/'issued'
    target.mkdir()
    receipt = dict(study=666,plan=PLAN,reference=REPLAY,projection=check,versions=versions,code=code,
                   sensors=list(sensors),nominee='shared',cases={},files={})
    for name,nl,ramp in GRID:
        pressure()
        pair = []
        for tol,tag in [(1.e-8,'standard'),(1.e-10,'tight')]:
            print(name,nl,ramp,tol,flush=True)
            block = run(cell,external,nl,ramp,weights,tol,base)
            pair.append(block)
            path = target/(name+'_'+tag+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,**block,species=cell.species,sensors=list(sensors))
            receipt['files'][path.name] = base.digest(path)
        gaps = base.compare(*pair)
        v = pair[-1]
        if name=='original':
            with np.load(reference/'tight.npz') as parent:
                np.testing.assert_array_equal(parent['species'],cell.species)
                for k in ('own','matched'):
                    np.testing.assert_allclose(parent[k],v[k],atol=1.e-8,rtol=1.e-8)
                    gaps['replay_'+k] = float(np.max(abs(parent[k]-v[k])))
        start = {k:float(v['prep'][cell.species.index(k),-1]) for k in ('E','E1','INS')}
        peak = {k:sampled(v[k],v['minutes']) for k in ('own','matched')}
        receipt['cases'][name] = dict(nl=nl,ramp=ramp,precision=gaps,start=start,peak=peak,
            minimum=float(min(v[k].min() for k in ('prep','on','off'))),
            responds=bool(max(map(abs,peak['own']))>=.1))
        print(name,start,peak['own'],flush=True)
    if any(base.digest(base.REPO/s)!=h for s,h in code.items()):
        raise ValueError('Code changed')
    with (target/'issued.json').open('x') as out:
        print(json.dumps(receipt,indent=2,allow_nan=False),file=out)
    print(base.digest(target/'issued.json'))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
