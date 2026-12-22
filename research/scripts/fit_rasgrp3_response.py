"""Calibrate the existing RASGRP3 transient promoter at one HGF dose and transfer its cell equations."""
import argparse
from hashlib import sha256
from math import exp,log2
from pathlib import Path

import libsbml
import numpy as np
from scipy.optimize import brentq

from fit_erk_rna_response import background,solve
from fit_hgf_signal_availability import FIT,HGF_MASS,trajectory
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

NAME='flat_transient_gain_RASGRP3'
COHORT=RESULTS/'chodosh_hgf_rna_score.json.gz'
GAIN=RESULTS/'rasgrp3_one_dose_gain.json.gz'
PLAN=ROOT/'docs/RASGRP3_RESPONSE_TRANSFER_PLAN.md'


def edited_gain(xml,value):
    require(np.isfinite(value) and -8<=value<=8,'Gain outside the original promoter fit domain')
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    p=model.getParameter(NAME);birth=model.getReaction('vTC83');loss=model.getReaction('vTCd83')
    require(birth.getProduct(0).getSpecies()=='m_RASGRP3' and loss.getReactant(0).getSpecies()=='m_RASGRP3'
            and NAME in libsbml.formulaToL3String(birth.getKineticLaw().getMath())
            and libsbml.formulaToL3String(loss.getKineticLaw().getMath())=='k2944 * m_RASGRP3 * Cytoplasm','Different native RASGRP3 regulation')
    require(p.setValue(value)==0,'Cannot set the source transcription gain')
    return libsbml.writeSBMLToString(doc)


def calibrate():
    observed=read_json(COHORT)['primary']['observed']['15']['RASGRP3']
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    rhs=ConcentrationRHS(parent,{k:0. for k in LIGANDS});idx=rhs.species.index('m_RASGRP3')
    original=float(rhs.roadrunner[NAME]);fraction=read_json(FIT)['fraction'];measurements={}
    def discrepancy(gain):
        if gain not in measurements:
            rhs.roadrunner[NAME]=gain
            prepared=solve(rhs,rhs.initial_state,[0,1080],1e-9).y[:,-1]
            sham=trajectory(rhs,prepared,'HGF',0.,[0,240],1e-9)[idx,-1]
            treated=trajectory(rhs,prepared,'HGF',15*fraction/HGF_MASS,[0,240],1e-9)[idx,-1]
            loss=float(rhs.roadrunner['k2944'])
            measurements[gain]=dict(forecast_log2=log2(treated/sham),prepared_nM=float(prepared[idx]),vehicle_nM=float(sham),treated_nM=float(treated),
                                    minimum_fold_given_zero_birth=float(prepared[idx]*exp(-loss*240*60)/sham))
        return measurements[gain]['forecast_log2']-observed
    discrepancy(original)
    require(abs(measurements[original]['forecast_log2']-read_json(COHORT)['forecast_log2']['15']['fitted']['RASGRP3'])<1e-5,
            'Original human response did not replay')
    threshold=(-8.,8.)
    gain=brentq(discrepancy,*threshold,xtol=1e-7) if discrepancy(threshold[0])*discrepancy(threshold[1])<=0 else None
    if gain is not None:
        require(abs(discrepancy(gain))<1e-6,'RNA calibration does not reproduce the specified donor')
    return dict(observed_log2=observed,source_dose_label=15,estimated_gain=gain,original_gain=original,calibration=measurements,
                sbml_sha256=sha256(edited_gain(parent,gain).encode()).hexdigest() if gain is not None else None,
                input_fraction=fraction,donor_sha256=sha(COHORT),hgf_fit_sha256=sha(FIT),plan_sha256=sha(PLAN),runner_sha256=sha(Path(__file__)))


def forecast(grade,export):
    fit=read_json(GAIN);tol=1e-9 if grade=='tight' else 1e-8
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml=edited_gain(parent,fit['estimated_gain'])
    require(sha256(xml.encode()).hexdigest()==fit['sbml_sha256'],'Calibrated RASGRP3 equations changed')
    if export:
        export.write_text(xml)
    rhs=ConcentrationRHS(xml,{k:0. for k in LIGANDS})
    symbols=[*read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'],'MYC','DUSP6']
    coords=[rhs.species.index('m_'+g) for g in symbols]
    prepared=solve(rhs,rhs.initial_state,[0,18*60,48*60,60*60],tol).y
    def logs(x,base):
        require(np.min(x)>0 and np.min(base)>0,'Invalid RNA stock')
        return dict(zip(symbols,np.log2(x/base).tolist()))
    times=[0,240]
    control=trajectory(rhs,prepared[:,1],'HGF',0.,times,tol)[coords]
    hgf={str(d):logs(trajectory(rhs,prepared[:,1],'HGF',d*fit['input_fraction']/HGF_MASS,times,tol)[coords],control) for d in (1,3,7.5,15,30)}
    scenarios={}
    for name,idx,exposures,times in [('Carrera',2,[('E',3.12)],[0,30,90,180]),
                                     ('complete_medium',3,[('E',3.12),('INS',1722.)],[0,180,360,540,720,900,1440])]:
        start=prepared[:,idx].copy()
        for l,d in exposures:
            start=add_ligand_bolus(rhs.species,start,l,d)
        y=solve(rhs,start,times,tol).y[coords]
        scenarios[name]=dict(minutes=times,rna_log2_vs_time_zero=logs(y,y[:,0,None]))
    return dict(HGF_four_hours=hgf,independent_studies=scenarios,sbml_sha256=fit['sbml_sha256'],fit_sha256=sha(GAIN),grade=grade)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('mode',choices=['fit','standard','tight'])
    cli.add_argument('--export',type=Path);args=cli.parse_args()
    if args.mode=='fit':
        save(GAIN,calibrate())
    elif read_json(GAIN)['estimated_gain'] is not None:
        save(RESULTS/f'rasgrp3_response_{args.mode}.json.gz',forecast(args.mode,args.export))
