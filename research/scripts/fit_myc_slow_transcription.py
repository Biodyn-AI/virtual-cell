"""Calibrate one MYC transcription gain at 24 h and freeze other assay forecasts."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from simulate_myc_protein_kinetics import ROOT, NUCLEUS_L, AVOGADRO, integrate, selected_model
from vhcell.myc_slow_transcription import apply_slow_myc_sbml
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

LATE=[0,60,240,480,1440,2880]
RNA=[0,20,40,60,120,240,480]
PROTEIN=[0,20,40,60,120,240,360,480,720,960,1200,1440,1800,2880]
TRAINING='d65843a230667a7a57c047bb9cae63c38a4672df8f5b4d9c4211eef005b83b58'


def arm(rhs,initial,dose,minutes,rtol):
    times=np.array(minutes,dtype=float)
    start=add_ligand_bolus(rhs.species,initial,'E',dose)
    response=integrate(rhs,start,times,rtol)
    states=response.sol(times*60.)
    def signal(name):return states[rhs.species.index(name)]
    if not np.isfinite(states).all() or min(signal('m_MYC'))<=0 or min(signal('cMyc'))<=0:
        raise ValueError('Invalid expression stocks')
    for name in ('myc_delay_1','myc_delay_2'):
        fraction=signal(name)
        if fraction.min() < -1e-10 or fraction.max()>1+1e-10:
            raise ValueError('Delayed activity outside [0,1]')
    return dict(rna_nM=signal('m_MYC').tolist(),protein_copies=(signal('cMyc')*NUCLEUS_L*1.e-9*AVOGADRO).tolist(),
                activity=signal('dusp6_inducible_activity').tolist(),first_stage=signal('myc_delay_1').tolist(),
                second_stage=signal('myc_delay_2').tolist()),states


def compare_states(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Incomplete state comparison')
    return float(np.max(abs(a-b)/(1.e-9+1.e-5*np.maximum(abs(a),abs(b)))))


def fit(tau):
    training=(ROOT/'results/myc_late_independent_rna_forecast.json').read_bytes()
    if sha256(training).hexdigest()!=TRAINING:
        raise ValueError('Independent calibrating observation changed')
    target=json.loads(training)['independent_RNA']['fold']
    parent=selected_model()
    rhs=ConcentrationRHS(apply_slow_myc_sbml(parent,tau,0.),{n:0. for n in LIGANDS})
    @lru_cache(maxsize=None)
    def objective(gain):
        rhs.roadrunner['myc_delay_gain']=gain
        pre=preincubate(rhs,18*3600.,rtol=1.e-7,atol=1.e-12).y[:,-1]
        endpoints=[arm(rhs,pre,dose,[0,1440],1e-7)[0]['rna_nM'][-1] for dose in (0.,1.56)]
        fold=endpoints[1]/endpoints[0]
        print(f'{tau:g} h, gain {gain:.7g}, training RNA {fold:.7g}',flush=True)
        return math.log(fold/target)
    upper=1.
    while objective(upper)<0 and upper<128:
        upper*=2
    if objective(upper)<0 or objective(0.)>0:
        raise ValueError('A positive delayed gain cannot reproduce the independent 24 h observation')
    gain=brentq(objective,0.,upper,xtol=1e-8)
    source=apply_slow_myc_sbml(parent,tau,gain)
    rhs=ConcentrationRHS(source,{n:0. for n in LIGANDS})
    arms={}
    standard={}
    errors={}
    for rtol in (1e-9,1e-11):
        prep=preincubate(rhs,48*3600.,rtol=rtol,atol=1e-14,sample_seconds=(18*3600.,20*3600.,24*3600.))
        if not standard:
            standard['preparation']=prep.y
        else:
            errors['preparation']=compare_states(standard['preparation'],prep.y)
        for label,h,dose,mins in [('Gross_PBS',18,0.,LATE),('Gross_EGF',18,1.56,LATE),
                                  ('Amit',24,3.12,RNA),('Zeisel',48,3.12,RNA),('Golan',20,3.12,PROTEIN)]:
            pre=prep.y[:,list(prep.t).index(h*3600)]
            record,states=arm(rhs,pre,dose,mins,rtol)
            if label in standard:errors[label]=compare_states(standard[label],states)
            else:standard[label]=states
            arms[label]=dict(minutes=mins,**record)
    if max(errors.values())>1:
        raise ValueError('All-state precision failed: '+str(errors))
    def matched(key):
        return (np.array(arms['Gross_EGF'][key])/arms['Gross_PBS'][key]).tolist()
    rna=matched('rna_nM')
    if abs(math.log2(rna[-2]/target))>.001:
        raise ValueError('Serialized candidate does not reproduce training RNA')
    return dict(tau_hours=tau,gain=gain,training_RNA_fold=target,sbml_sha256=sha256(source.encode()).hexdigest(),
                training_sha256=TRAINING,source_states=len(rhs.species),all_state_max_scaled_errors=errors,
                arms=arms,Gross_RNA_fold=rna,Gross_protein_fold=matched('protein_copies'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tau-hours',type=float,choices=(6.,12.),required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--export-sbml',type=Path)
    args=parser.parse_args()
    if (args.out is None)==(args.export_sbml is None):
        parser.error('Choose a new forecast file or an SBML export')
    if args.export_sbml:
        fit_file=ROOT/f'results/myc_slow_{args.tau_hours:g}h_forecast.json'
        observed=json.loads(fit_file.read_bytes())
        if observed['tau_hours']!=args.tau_hours or observed['training_sha256']!=TRAINING:
            raise ValueError('Delayed calibration identity changed')
        source=apply_slow_myc_sbml(selected_model(),args.tau_hours,observed['gain'])
        if sha256(source.encode()).hexdigest()!=observed['sbml_sha256']:
            raise ValueError('Serialized candidate identity mismatch')
        with args.export_sbml.open('x') as out:out.write(source)
    else:
        result=fit(args.tau_hours)
        with args.out.open('x') as out:
            json.dump(result,out,allow_nan=False,separators=(',',':'))
            out.write('\n')


if __name__=='__main__':
    main()
