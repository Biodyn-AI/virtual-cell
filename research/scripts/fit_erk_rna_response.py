"""Fit effective transcription sensitivity on GSE69822 and freeze four full-model RNA experiments."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from forecast_ieg_pulses import FIT, SOURCE
from predict_egf_glycolysis import scaled
from vhcell.dusp6_feedback import ACTIVITY, build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.erk_rna_response import SELECTED_SHA, apply_erk_rna_response, fit_gain, transcription_map
from vhcell.ieg_variants import apply_expression_revision
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

SERIES = {'GSE69822': (0,1.56,[0,15,40,90,180,300]),
          'GSE6784': (24,3.12,[0,20,40,60,120,240,480]),
          'GSE254479': (48,3.12,[0,540,720,900]),
          'GSE282654': (18,1.56,[0,1440])}
CALIBRATION = ROOT/'results/gse69822_regulated_rna_module_impact.json'
FIT_OUTPUT = ROOT/'results/erk_broad_rna_fit.json'


def background():
    settings = Dusp6Memory(**json.loads(FIT.read_bytes())['parameters'])
    model, _ = apply_expression_revision(build_feedback_sbml((ROOT/SOURCE).read_text(),settings),
                                         'myc_only',ROOT/'results')
    if sha256(model.encode()).hexdigest()!=SELECTED_SHA:
        raise ValueError('Reference expression model changed')
    return model


def solve(rhs,initial,minutes,rtol,*,dense=False):
    times = np.asarray(minutes,dtype=float)*60
    output = solve_ivp(rhs,(0.,times[-1]),initial,t_eval=times,method='BDF',
                       jac=BoundedSparseJacobian(rhs),rtol=rtol,atol=1e-14,dense_output=dense)
    if not output.success or not np.array_equal(times,output.t) or not np.isfinite(output.y).all():
        raise ValueError('Incomplete expression solve: '+output.message)
    return output


def calibrate(model):
    payload = CALIBRATION.read_bytes()
    if sha256(payload).hexdigest()!='34856fa6744159af554cc9af0e6ca2c936b986f1ab8d2f5b71f06a1f144a55cd':
        raise ValueError('Unexpected calibration panel')
    rows = json.loads(payload)['genes']
    genes = sorted(rows.keys()-{'DUSP6','FOS','MYC','ERBB4'})
    if len(genes)!=20:
        raise ValueError('Expected 20 calibration RNAs')
    _,dose,minutes = SERIES['GSE69822']
    rhs = ConcentrationRHS(model,{n:dose if n=='E' else 0. for n in LIGANDS})
    signal = solve(rhs,rhs.initial_state,minutes,1e-10,dense=True)
    mapping = transcription_map(ET.fromstring(model),genes)
    mrna = [rhs.species.index('m_'+g) for g in genes]
    activity = rhs.species.index(ACTIVITY)
    reaction_ids = list(rhs.roadrunner.model.getReactionIds())
    births = [reaction_ids.index(mapping[g][0]) for g in genes]
    volumes = np.array([mapping[g][1] for g in genes])
    losses = np.array([mapping[g][2] for g in genes])

    def sensitivity(seconds,increment):
        # On a fixed signaling trajectory dRNA/dgain obeys a scalar linear ODE for each gene.
        state = signal.sol(seconds)
        rhs(seconds,state)
        rates = np.asarray(rhs.roadrunner.model.getReactionRates())[births]
        return rates/volumes*state[activity] - losses*increment

    unit = solve_ivp(sensitivity,(0.,signal.t[-1]),np.zeros(len(genes)),t_eval=signal.t,method='DOP853',
                     rtol=1e-9,atol=1e-15)
    if not unit.success or not np.isfinite(unit.y).all():
        raise ValueError('RNA response integral failed')
    baseline = signal.y[mrna,1:]/signal.y[mrna,:1]
    responses = unit.y[:,1:]/signal.y[mrna,:1]
    observed = np.array([rows[g]['observed_fold'][1:] for g in genes])
    prior = np.array([rows[g]['forecast_fold']['myc_only'][1:] for g in genes])
    if not np.allclose(baseline,prior,atol=1e-8,rtol=1e-6):
        raise ValueError('Selected training trajectory failed replay')
    scores = {}
    for penalty in (0.01,0.1,1.):
        errors = []
        for i in range(len(genes)):
            for j in range(len(minutes)-1):
                keep = np.arange(len(minutes)-1)!=j
                fitted = fit_gain(baseline[i,keep],responses[i,keep],observed[i,keep],penalty)
                errors.append(abs(np.log2((baseline[i,j]+fitted*responses[i,j])/observed[i,j])))
        scores[penalty] = float(np.mean(errors))
    selected = min(scores,key=lambda v:(scores[v],-v))
    gains={g:fit_gain(baseline[i],responses[i],observed[i],selected) for i,g in enumerate(genes)}
    return dict(training_series='GSE69822',input_sha256=sha256(payload).hexdigest(),reference_sha256=SELECTED_SHA,
                minutes=minutes,penalty=selected,time_omission_mae_log2=scores,gains=gains)


def forecast(model,genes,series,*,protocol=None,paired=None):
    prep,dose,minutes=SERIES[series] if protocol is None else protocol
    if paired is None:
        paired = series=='GSE282654'
    rhs=ConcentrationRHS(model,{n:0. for n in LIGANDS})
    indices=[rhs.species.index('m_'+g) for g in genes]
    coarse={}
    errors={}
    for grade,rtol in [('standard',1e-9),('tight',1e-11)]:
        initial=rhs.initial_state.copy()
        if prep:
            initial=preincubate(rhs,prep*3600.,rtol=rtol,atol=1e-14).y[:,-1]
        matrices={'preparation':initial}
        for label,d in ([('EGF',dose),('PBS',0.)] if paired else [('EGF',dose)]):
            matrices[label]=solve(rhs,add_ligand_bolus(rhs.species,initial,'E',d),minutes,rtol).y
        if grade=='standard':
            coarse=matrices
        else:
            errors={label:scaled(np,coarse[label],a,1e-9) for label,a in matrices.items()}
            if max(errors.values())>1:
                raise ValueError(f'{series} precision failed: {errors}')
            samples=matrices['EGF'][indices]
            denominator=matrices['PBS'][indices] if 'PBS' in matrices else samples[:,:1]
            folds=samples/denominator
            if not np.isfinite(folds).all() or folds.min()<=0 or not np.all(folds[:,0]==1):
                raise ValueError('Invalid RNA folds')
    return dict(series=series,rna_minutes=minutes,deprivation_hours=prep,bolus_nM=dose,
                sbml_sha256=sha256(model.encode()).hexdigest(),all_state_precision=errors,
                models={'erk_gene_gain':{g:{'rna_fold':fold.tolist()} for g,fold in zip(genes,folds)}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',choices=['fit',*SERIES])
    args=parser.parse_args()
    source=background()
    if args.run=='fit':
        report=calibrate(source)
        path=FIT_OUTPUT
    else:
        fit=json.loads(FIT_OUTPUT.read_bytes())
        variant=apply_erk_rna_response(source,fit['gains'])
        report=forecast(variant,sorted(fit['gains']),args.run)
        report['calibration_sha256']=sha256(FIT_OUTPUT.read_bytes()).hexdigest()
        path=ROOT/'results'/('erk_broad_'+args.run.lower()+'.json')
    with path.open('x') as stream:
        json.dump(report,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    main()
