"""Freeze native adult ventricular repolarization predictions using independent channel-block data."""
import argparse
import csv
import ctypes
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import odeint
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.cardiomyocyte import NativeModel, native_apd, pacing_segments

CHANNELS = ('hERG','CaL','Late_sodium','Peak_sodium','IKs','IK1','Ito')
MULTIPLIERS = (('IKr_multiplier',),('ICaLPCa_multiplier',),('INaL_multiplier',),
               ('INa_multiplier',),('IKs_multiplier',),('IK1_multiplier',),
               ('Itos_multiplier','Itof_multiplier'))
TRAIN = {'bepridil','chlorpromazine','cisapride','diltiazem','dofetilide','mexiletine',
         'ondansetron','quinidine','ranolazine','sotalol','terfenadine','verapamil'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def drug_key(value):
    name=value.lower().strip()
    return 'sotalol' if name in ('d,l sotalol','d,l,sotalol') else name


def channel_blocks(row, micromolar):
    if not np.isfinite(micromolar) or micromolar<0:
        raise ValueError('Concentration must be finite and nonnegative')
    fractions=[]
    for name in CHANNELS:
        midpoint,slope=float(row[name+'IC50']),float(row[name+'h'])
        if midpoint==0 and slope==0:
            fractions.append(0.)
        elif min(midpoint,slope)<=0 or not np.isfinite([midpoint,slope]).all():
            raise ValueError('Invalid Hill pair for '+name)
        else:
            fractions.append(float(expit(slope*np.log(micromolar*1000/midpoint))) if micromolar else 0.)
    return np.array(fractions)


def perturbations(fractions,mode):
    b=np.asarray(fractions,float).copy()
    if b.shape!=(7,) or not np.isfinite(b).all() or np.any((b<0)|(b>1)):
        raise ValueError('Expected seven measured fractional inhibitions')
    if mode=='herg_only': b[1:]=0
    elif mode=='no_calcium': b[1]=0
    elif mode!='full': raise ValueError(mode)
    return {name:1.-blocked for targets,blocked in zip(MULTIPLIERS,b) for name in targets}


def simulate(native_dir, fractions, mode):
    lib=next(p for p in (native_dir/'libtworld.so',native_dir/'libtworld.dylib') if p.is_file())
    model=NativeModel(lib,native_dir/'metadata.json')
    for name,mult in perturbations(fractions,mode).items():
        i=model.index('constants','multipliers',name,'dimensionless')
        model.arrays['constants'][i]*=mult
    model.library.computeComputedConstants(0.,*model._arguments())
    # The pinned 93-state C equations expose rates directly. Avoid calculating unrelated
    # readouts on each solver iteration; retain those buffers for the full native RHS.
    raw=ctypes.CDLL(str(lib.resolve()))
    rates=raw.computeRates
    rates.restype=None;rates.argtypes=[ctypes.c_double]+[ctypes.c_void_p]*5
    tails=[a.ctypes.data for a in model._arguments()[1:]]
    period=model.constant('i_Stim_Period','millisecond');pulse=model.constant('i_Stim_PulseDuration','millisecond')
    x=model.initial_states.copy(); curves=[]
    for left,right in pacing_segments(0,period,pulse,3):
        low,high=np.nextafter(left,right),np.nextafter(right,left)
        def rhs(values,time):
            rates(min(max(time,low),high),values.ctypes.data,*tails)
            return model.rates.copy()
        # Only the last beat needs dense samples. Explicit boundaries preserve the stimulus.
        t=np.arange(left,right,.5) if left>=2*period else np.array([left])
        t=np.append(t,right)
        y,info=odeint(rhs,x,t,rtol=2e-6,atol=2e-9,hmax=3.,mxstep=30000,full_output=True,tcrit=[right])
        if info['message']!='Integration successful.' or not np.isfinite(y).all():
            raise RuntimeError(f"Native solve failed on {left}–{right}: {info['message']}")
        if left>=2*period: curves.append((t[:-1],y[:-1,[model.v_index,model.ca_index]]))
        x=y[-1].copy()
    t=np.concatenate([row[0] for row in curves]+[np.array([3*period])]);s=np.vstack([row[1] for row in curves]+[x[[model.v_index,model.ca_index]]]);v,ca=s.T
    capture=bool(v.max()-v[0]>=40 and v.max()>-20)
    repolarized=bool(v[-1]<v[0]+.1*(v.max()-v[0]))
    apd=native_apd(t,v) if capture and repolarized else None
    return {'apd90_ms':apd,'cad90_ms':native_apd(t,ca),'capture':capture,'repolarized':repolarized,
            'peak_voltage_mv':float(v.max()),'end_voltage_mv':float(v[-1]),'calcium_amplitude_nm':float(np.ptp(ca)*1e6)}


def run_one(args):
    native,drug,dose,concentration,fractions,mode=args
    values=simulate(native,fractions,mode)
    return dict(drug=drug,dose=dose,micromolar=concentration,mode=mode,blocks=fractions.tolist(),**values)


def freeze(source,native,output,workers):
    if output.exists(): raise ValueError('Frozen predictions already exist')
    hill={row['drug']:row for row in csv.DictReader((source/'newCiPA.csv').open())}
    design=json.loads((source/'design_um.json').read_text());jobs=[]
    if len(design)!=28 or not TRAIN.issubset(design): raise ValueError('Unexpected design roster')
    vehicle=simulate(native,np.zeros(7),'full')
    if abs(vehicle['apd90_ms']-269.5617203556617)>.15: raise ValueError('Failed three-beat native reference')
    for drug,concentrations in sorted(design.items()):
        if len(concentrations)!=4 or np.any(np.diff(concentrations)<=0):raise ValueError(drug)
        for dose,concentration in enumerate(concentrations,1):
            fractions=channel_blocks(hill[drug],concentration)
            for mode in ('full','herg_only','no_calcium'):
                jobs.append((native,drug,dose,concentration,fractions,mode))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(run_one,jobs))
    result={'frozen_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':{k:digest(source/k) for k in ('newCiPA.csv','design_um.json')},
            'native_c_sha256':digest(native/'model.c'),'native_metadata_sha256':digest(native/'metadata.json'),
            'script_sha256':digest(__file__),'channels':CHANNELS,'vehicle':vehicle,'rows':rows}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(len(rows),'native predictions; vehicle APD90',vehicle['apd90_ms'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','native','output'):p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args();freeze(a.source,a.native,a.output,a.workers)
