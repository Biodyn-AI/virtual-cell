"""Calibrate the opt-in DUSP6 transcription state and issue the external time-course forecast."""
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import signal
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.dusp6_memory import Dusp6Memory

CODE='src/vhcell/dusp6_memory.py'
SELF='scripts/fit_dusp6_memory.py'
EARLY='scripts/native_early_dusp6.py'
SOURCE_ANCHOR='results/native_early_dusp6.json'
ARRAY='results/gse24391_dusp6.json'
TRAIN24='results/gse282654_dusp6_score.json'
TEST24='results/gse152409_dusp6_score.json'
OUT='results/dusp6_memory_candidate.json'
PINS={CODE:'5fa7d029d97c3e59621202ae51fd7bdb8ec5fe89c2d04c76f386e0c91e9fe8f6',
      EARLY:'ebe1935fd84687fee87c6b85b4ea4d4d619cb5fe73984ca72f36e8edddafa9da',
      SOURCE_ANCHOR:'4d40c7b2a3e7dfae9278686df8f93b94607cfa0b83cb1d66c315f2c90dadee4f',
      ARRAY:'3d17c03f77d1c938ad037a426bb6f16d287e65b148414778488f363ca5982db0',
      TRAIN24:'65d9a33fcc625f68c3842d01245b31cf90e0f20fdac1b10934c8a5a4d2cc8a1f',
      TEST24:'32072417842afd8d2b10dcb81921b8c5102fddd843abed1a14da648d89e5060d'}
TRAIN=[20,60,240]
HELD=[40,120,480]
EXTERNAL=[0,15,40,90,180,300]
BOUNDS=np.log([[.0001,30.],[100.,86400.]])


def need(ok,reason):
    if not ok: raise ValueError(reason)


def checked(name,sha):
    b=(ROOT/name).read_bytes()
    need(hashlib.sha256(b).hexdigest()==sha,'Input identity '+name)
    return b


def acquire(helpers,native):
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS,integrate_sparse
    source=checked(native['SOURCE'],native['PINS'][native['SOURCE']])
    k=runpy.run_path(str(ROOT/helpers['AUDIT']))['audit'](source)
    p=tuple(float(k['k2812_'+str(i)]) for i in range(1,7))
    root=ET.fromstring(source)
    sp={e.get('id'):e for e in root.iterfind('.//{*}species')}
    vol={e.get('id'):float(e.get('size')) for e in root.iterfind('.//{*}compartment')}
    a,i=(Fraction(sp[n].get('initialConcentration')) for n in ('ag_DUSP6','ig_DUSP6'))
    need(k['k2530']*i==k['k2671']*a,'Active promoter equilibrium')
    common=dict(active_promoter=float(a),initial_rna=float(sp['m_DUSP6'].get('initialConcentration')),
                basal=p[0],native_gain=p[1],loss=float(k['k2953']))
    anchor=json.loads(checked(SOURCE_ANCHOR,PINS[SOURCE_ANCHOR]))
    reference={c['dose_nM']:c for c in anchor['cases']}
    drives={}
    anchor_error=0.
    for dose,duration in ((0.,1440),(1.56,1440),(3.12,480)):
        requested={n:(dose if n=='E' else 0.) for n in LIGANDS}
        rhs=ConcentrationRHS(source.decode(),requested)
        need(len(rhs.species)==len(set(rhs.species))==1196,'Native coordinate count')
        native['verify_ligands'](requested,{n:float(rhs.initial_state[rhs.species.index(n)]) for n in LIGANDS},
                                  {n:vol[sp[n].get('compartment')] for n in LIGANDS})
        idx=[rhs.species.index(n) for n in ('m_DUSP6','ag_DUSP6','ppERKnuc','pRSKnuc')]
        for grade,step in (('standard',30),('tight',15)):
            t=np.arange(0,duration*60+1,step,dtype=float)
            s=integrate_sparse(rhs,t,relative_tolerance=native['TOLERANCES'][grade],absolute_tolerance=1e-12,jacobian_mode='fixed')
            trace=s['trajectory']
            need(s['success'] and s['all_finite'] and np.array_equal(trace[:,0],t),'Complete native drive')
            selected=trace[:,np.asarray(idx)+1]
            need(np.max(abs(selected[:,1]-float(a)))<=1e-16 and selected[0,0]==common['initial_rna'],'Native promoter/starting stock')
            out=helpers['outputs'](np,selected,p)
            drives[dose,grade]=(t,out['H'],selected[:,0].copy())
            if grade=='tight':
                indices=np.array(anchor['minutes'])*60//step
                for series in ('H','RNA_fold'):
                    anchor_error=max(anchor_error,*[native['scaled_error'](x,y) for x,y in zip(out[series][indices],reference[dose][series])])
            del s,trace,selected
    need(anchor_error<=1,'Source anchor')
    return drives,common,anchor_error


def folds(grid,minutes):
    t,_,m=grid
    idx=np.searchsorted(t,np.asarray(minutes)*60)
    need(np.array_equal(t[idx],np.asarray(minutes)*60),'Exact requested grid')
    return m[idx]/m[0]


def observations(grids,minutes):
    # Array probes reference their own pretreatment controls; sequencing uses same-time PBS.
    early=folds(grids[3.12],minutes)
    late=grids[1.56][2][-1]/grids[0.][2][-1]
    return np.r_[early,late]


def simulate(drives,common,parameters,grade='tight',instantaneous=False):
    model=Dusp6Memory(*parameters)
    grids={}
    for dose in (0.,1.56,3.12):
        t,h,_=drives[dose,grade]
        states=model.replay(t,h,**common,instantaneous=instantaneous)
        grids[dose]=(t,states[:,0],states[:,1])
    return grids


def metrics(pred,truth):
    errors=np.log2(pred)-np.log2(truth)
    return dict(fold=pred.tolist(),error_log2=errors.tolist(),mae_log2=float(np.mean(abs(errors))))


def fit(drives,common):
    array=json.loads(checked(ARRAY,PINS[ARRAY]))
    measured=array['fixed_core_exon_proxy']['median_probe_fold']
    minutes=array['times_minutes']
    # Only the three named array points enter the residual or any optimizer decision.
    truth=np.r_[[measured[minutes.index(v)] for v in TRAIN],
                2**json.loads(checked(TRAIN24,PINS[TRAIN24]))['observed_log2_EGF_over_PBS']]
    resting=drives[0.,'tight'][1][0]
    need(all(abs(d[1][0]-resting)<1e-15 for d in drives.values()),'Matched resting H')
    def residual(theta,instant=False):
        gain,tau=np.exp(theta) if not instant else (np.exp(theta[0]),60.)
        g=simulate(drives,common,(gain,tau,resting),instantaneous=instant)
        return np.log2(observations(g,TRAIN))-np.log2(truth)
    solutions=[least_squares(residual,np.log(s),bounds=BOUNDS,ftol=1e-10,xtol=1e-10,gtol=1e-10)
               for s in ((.05,300.),(.5,3600.),(2.,28800.))]
    need(all(s.success for s in solutions),'Fit termination')
    best=min(solutions,key=lambda s:s.cost)
    need(max(s.cost-best.cost for s in solutions)<1e-6,'Inconsistent multistart objective')
    gain,tau=np.exp(best.x)
    parameters=(gain,tau,resting)
    calibrated=least_squares(lambda q:residual(q,True),[best.x[0]],bounds=BOUNDS[:,0],ftol=1e-10,xtol=1e-10)
    need(calibrated.success,'Instantaneous comparator fit')
    instant_gain=float(np.exp(calibrated.x[0]))
    # Freeze parameter values and the future grid before reading the 24 h replication.
    model=simulate(drives,common,parameters)
    native={d:drives[d,'tight'] for d in model}
    output=dict(minutes=EXTERNAL,native_fold=folds(native[1.56],EXTERNAL).tolist(),
                revised_fold=folds(model[1.56],EXTERNAL).tolist(),parameters=asdict(Dusp6Memory(*parameters)),
                modeled_vehicle_own_t0=folds(model[0.],EXTERNAL).tolist(),
                native_vehicle_own_t0=folds(native[0.],EXTERNAL).tolist(),
                future_activity=model[1.56][1][np.array(EXTERNAL)*4].tolist(),
                source_constants=common, scope='one-way native ERK/RSK replay; no downstream feedback or refit',
                training_minutes=TRAIN,testing_minutes=HELD,late_hours=24,training_fold=truth.tolist(),
                native_input_grid_seconds=15,fit_parameter_bounds=np.exp(BOUNDS).tolist(),
                log_parameter_jacobian_singular_values=np.linalg.svd(best.jac,compute_uv=False).tolist(),
                optimum_active_bounds=best.active_mask.tolist(),multistart_squared_cost=[2*s.cost for s in solutions],
                fit_objective='sum of four squared log2-fold errors with equal weight',
                instantaneous_comparator_gain=instant_gain)
    output['propagated_stock_nM']={str(d):dict(minutes=EXTERNAL,
        RNA_nM=(folds(v,EXTERNAL)*v[2][0]).tolist()) for d,v in model.items()}
    checked24=json.loads(checked(TEST24,PINS[TEST24]))
    held_truth=np.r_[[measured[minutes.index(v)] for v in HELD],checked24['contrasts']['primary']['fold']]
    output['retrospective_test_fold']=held_truth.tolist()
    comparisons={'candidate':model,'native':native,
        'instantaneous_same_gain':simulate(drives,common,parameters,instantaneous=True),
        'immediate_only_refitted':simulate(drives,common,(instant_gain,tau,resting),instantaneous=True),
        'no_inducible_state':simulate(drives,common,(0.,tau,resting))}
    output['comparison']={name:dict(train=metrics(observations(g,TRAIN),truth),
                          held=metrics(observations(g,HELD),held_truth)) for name,g in comparisons.items()}
    output['comparison']['no_change']=dict(train=metrics(np.ones(4),truth),held=metrics(np.ones(4),held_truth))
    standard=simulate(drives,common,parameters,grade='standard')
    # Separate time interpolation from native integration accuracy.
    coarsened={(d,'standard'):tuple(v[::2] for v in drives[d,'tight']) for d in model}
    coarse=simulate(coarsened,common,parameters,grade='standard')
    for label,other in [('coarse_grid_max_log2_error',coarse),('combined_numerical_max_log2_error',standard)]:
        error=max(np.max(np.abs(np.log2(other[d][2]/model[d][2][::2]))) for d in model)
        output[label]=float(error)
        need(error<.01,'Numerical trajectory agreement '+label)
    return output


def main():
    need(sys.platform=='linux' and os.sched_getaffinity(0)=={0} and os.environ.get('TMPDIR')=='/dev/shm'
         and not (ROOT/OUT).exists(),'CPU0 RAM-only fresh output')
    checked(EARLY,PINS[EARLY]);checked(CODE,PINS[CODE])
    h=runpy.run_path(str(ROOT/EARLY))
    for name,digest in h['PINS'].items(): checked(name,digest)
    native=runpy.run_path(str(ROOT/h['HELP']))
    for name,digest in native['PINS'].items(): checked(name,digest)
    start=time.monotonic();native['resource_check'](start,pre=True)
    resource.setrlimit(resource.RLIMIT_CPU,(420,421))
    signal.signal(signal.SIGALRM,lambda *_:native['resource_check'](start))
    signal.setitimer(signal.ITIMER_REAL,5,5)
    result=dict(passed=False,source_sha256=hashlib.sha256((ROOT/SELF).read_bytes()).hexdigest(),pinned_inputs=PINS)
    try:
        drives,common,error=acquire(h,native)
        result.update(native_reference_scaled_error=error,**fit(drives,common),passed=True)
    except Exception as exc:
        result['failure']=repr(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result['resources']=native['resource_check'](start)
    body=(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with (ROOT/OUT).open('xb') as handle:handle.write(body)
    return result['passed']


if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
