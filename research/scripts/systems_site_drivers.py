"""Protocol-specific SBML trajectories and kinase proxies for a site model."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import xml.etree.ElementTree as ET

import libsbml
import numpy as np
import roadrunner
import scipy
from scipy.integrate import solve_ivp

from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO/'models/MCF10A-TGF-augmented.xml.gz'
SOURCE = '61f5b4026e49021fcb0a5c69ef464a621426681a78691e4286081626ae0de743'
PLAN = '30766bf9cd97177459d597bc99441ec5a20b11ef3296d883c8b5c9c6e97f5c8c'
PROGRAMS = ('Feng','Feng_zero','Gross')
DIMERS = ('EE1E2','EE1Ev3','EE1E1','EE1EE1','EE1E3','EE1HE3','EE1E4','EE1HE4','E1HE3','E1HE4')
SENSORS = dict(ERK=('ppERK','ppERKnuc'),AKT=('ppAKT',),MEK=('ppMEK',),
               RSK=('pRSK','pRSKnuc'),S6K=('pS6K',),MTOR=('mTORC1active',),RAS=('RasT',))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blocks():
    if digest(MODEL)!=SOURCE:
        raise ValueError('Wrong whole-cell model')
    xml = gzip.decompress(MODEL.read_bytes()).decode()
    tree = ET.fromstring(xml)
    sizes = {c.get('id'):float(c.get('size')) for c in tree.iterfind('.//{*}compartment')}
    volumes = {s.get('id'):sizes[s.get('compartment')] for s in tree.iterfind('.//{*}species')}
    return xml,list(volumes),volumes


def pooling(names,volumes):
    tokens = [set(s.split('_')) for s in names]
    dimers = {'p'+s+suffix:(2 if s=='EE1EE1' else 1)
              for suffix in ('','int') for s in DIMERS}
    counted = {k:[len(t.intersection(ids)) for t in tokens] for k,ids in SENSORS.items()}
    counted['GSK3B'] = [int(name=='GSK3b') for name in names]
    counted['EGFR'] = [sum(dimers.get(t,0) for t in fields) for fields in tokens]
    factors = np.array([volumes[s] for s in names])
    return {k:factors*v for k,v in counted.items()}


def schedule(program):
    if program not in PROGRAMS:
        raise ValueError('Wrong program')
    early = np.arange(49)*.25
    if program=='Gross':
        return np.r_[early,np.arange(13,61),np.arange(65,301,5),np.arange(330,2881,30)]
    return early


def layout(program):
    if program not in PROGRAMS:
        raise ValueError('Wrong program')
    medium = dict.fromkeys(LIGANDS,0.)
    if program=='Feng':
        medium.update(E=3.12,INS=1.e7/5807.57)
    return medium


def contrasts(on,off):
    if (on.shape!=off.shape or not np.isfinite([on,off]).all()
            or not np.array_equal(on[:,0],off[:,0])):
        raise ValueError('Mismatched sensor traces')
    pad = np.maximum(1.e-26,np.max(abs(np.stack([on,off])),axis=(0,2))*1.e-6)
    if np.any(np.minimum(on,off)+pad[:,None]<=0):
        raise ArithmeticError('Nonpositive regularized pool')
    def fold(reference):
        return np.log2((on+pad[:,None])/(reference+pad[:,None]))
    return fold(on[:,[0]]),fold(off),pad


def compare(first,second):
    gaps = {}
    for key in ('own','matched','on','off'):
        x,y = first[key],second[key]
        if x.shape!=y.shape or not np.isfinite([x,y]).all():
            raise ValueError('Failed numeric replay')
        gaps[key+'_abs'] = float(abs(x-y).max())
        if key in ('own','matched') and gaps[key+'_abs']>.001:
            raise ArithmeticError('Sensor precision failed '+str(gaps))
        if key in ('on','off'):
            gaps[key+'_scaled'] = float((abs(x-y)/(1+abs(y))).max())
    return gaps


def integrate(rhs,y,minutes,tol):
    t = minutes*60.
    # The initial condition is known exactly. Avoid dense interpolation at t=0.
    if t[0]!=0 or not np.all(np.diff(t)>0):
        raise ValueError('Invalid times')
    output = solve_ivp(rhs,(0.,t[-1]),y,t_eval=t[1:],method='BDF',jac=BoundedSparseJacobian(rhs),
                       rtol=tol,atol=1.e-14)
    if not output.success or not np.array_equal(t[1:],output.t) or not np.isfinite(output.y).all():
        raise ValueError('Failed solver '+output.message)
    return np.column_stack([y,output.y])


def simulate(cell,times,program,tol,weights):
    hours,dose = (18,1.56) if program=='Gross' else (24,.156)
    initial = preincubate(cell,hours*3600,rtol=tol,atol=1.e-14).y[:,-1]
    y = add_ligand_bolus(cell.species,initial,'E',dose)
    delta = np.zeros_like(y)
    delta[cell.species.index('E')] = dose
    np.testing.assert_allclose(y-initial,delta,rtol=1.e-10,atol=1.e-13)
    on = integrate(cell,y,times,tol)
    off = integrate(cell,initial,times,tol)
    np.testing.assert_array_equal(on[:,0],y)
    np.testing.assert_array_equal(off[:,0],initial)
    treated,control = weights@on,weights@off
    own,matched,pad = contrasts(treated,control)
    if np.min([treated.min(),control.min()])<=0:
        raise ArithmeticError('Missing baseline, check mass balance')
    offset = np.log2(1+pad/np.minimum(treated.min(1),control.min(1)))
    return dict(on=on,off=off,own=own,matched=matched,pad=pad,regularization_bound=offset,
                treated=treated,control=control,minutes=times)


def main(dest,program):
    if digest(REPO/'docs/repeat_systems_site_drivers_plan.md')!=PLAN:
        raise ValueError('Protocol mismatch')
    versions = [libsbml.__version__,roadrunner.__version__,np.__version__,scipy.__version__]
    if versions!=['5.21.2','2.10.0','2.4.6','1.17.1'] or sys.version_info[:2]!=(3,12):
        raise ValueError('Solver environment changed')
    paths = ['scripts/systems_site_drivers.py','src/vhcell/signaling_sparse.py',
             'src/vhcell/preincubation.py','src/vhcell/signaling.py']
    code = {k:digest(REPO/k) for k in paths}
    medium,times = layout(program),schedule(program)
    dest = dest/program
    dest.mkdir()
    xml,order,volumes = blocks()
    print(program,'Building model',flush=True)
    rhs = ConcentrationRHS(xml,medium)
    if set(order)!=set(rhs.species) or len(rhs.species)!=1198:
        raise ValueError('Unexpected SBML components')
    sensors = pooling(rhs.species,volumes)
    weights = np.stack(list(sensors.values()))
    if np.min(weights.sum(1))<=0:
        raise ValueError('Empty sensor')
    with (dest/'sources.csv').open('x') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['sensor','native','factor'])
        for name,factors in sensors.items():
            for i in np.flatnonzero(factors):
                writer.writerow([name,rhs.species[i],factors[i]])
    runs = []
    for label,tol in [('standard',1.e-8),('tight',1.e-10)]:
        print(program,label,tol,flush=True)
        record = simulate(rhs,times,program,tol,weights)
        runs.append(record)
        with (dest/(label+'.npz')).open('xb') as f:
            np.savez_compressed(f,**record,species=np.array(rhs.species),sensors=list(sensors))
    errors = compare(*runs)
    if not all(code[k]==digest(REPO/k) for k in code):
        raise ValueError('Code changed')
    note = dict(versions=versions,python=platform.python_version(),model=SOURCE,plan=PLAN,
                program=program,settings=medium,code=code,times=times.tolist(),precision=errors,
                sensors=list(sensors),regularization_bound=runs[1]['regularization_bound'].tolist(),
                files={p.name:digest(p) for p in sorted(dest.iterdir())})
    with (dest/'issued.json').open('x') as out:
        print(json.dumps(note,indent=2,allow_nan=False),file=out)
    print(errors)
    print(digest(dest/'issued.json'))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
