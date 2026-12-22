"""Calibrate effective HGF availability using only the one-hour Gross phospho-ERK ligand contrast."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path

import libsbml
import numpy as np
from scipy.optimize import brentq

from fit_erk_rna_response import background,solve
from predict_erk_gse282654 import AUDIT,AUDIT_SHA
from score_flat90_transfer import RESULTS,ROOT,require,read_json,save,sha
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/HGF_SIGNAL_TO_RNA_TRANSFER_PLAN.md'
FIT=RESULTS/'hgf_erk_availability_fit.json.gz'
EP=RESULTS/'gross_rppa_erk_score.json'
HP=RESULTS/'dusp6_hgf_observation.json'
HGF_MASS=79.7


def contrast_target(vehicle,egf,hgf_fold,egf_fold):
    require(all(isfinite(x) for x in (vehicle,egf,hgf_fold,egf_fold)) and egf>vehicle and egf_fold>1 and hgf_fold>=1,
            'Ligand induced phospho-ERK signals have no identifiable common contrast')
    return vehicle+(egf-vehicle)*(hgf_fold-1)/(egf_fold-1)


def preparation(tol,withdrawal_hours):
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    rhs=ConcentrationRHS(xml,{n:0. for n in LIGANDS})
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    audit=ROOT/AUDIT
    require(sha(audit)==AUDIT_SHA,'ERK phosphoform ledger changed')
    sites=read_json(audit)['source_erk_species']
    weights=np.zeros(len(rhs.species))
    for species,r in sites.items():
        if r['activation_phosphate_ledger_weight']==2:
            weights[rhs.species.index(species)]=model.getCompartment(r['compartment']).getSize()
    require(weights.sum()>0,'No double-phosphorylated ERK')
    return rhs,solve(rhs,rhs.initial_state,[0,60*withdrawal_hours],tol).y[:,-1],weights,sha256(xml.encode()).hexdigest()


def trajectory(rhs,prepared,ligand,dose,times,tol):
    start=add_ligand_bolus(rhs.species,prepared,ligand,dose) if dose else prepared.copy()
    return solve(rhs,start,times,tol).y


def fit():
    require(sha(EP)=='a11eea5c24a9cb90e904c61db2171d428a5c8ce8897085c7009a713c606fe6bb' and
            sha(HP)=='0c782520617fdde3b2bd7274972bb6d231c73d3aa473e2afbecd0430293a6ad2','Gross donor changed')
    hgf=read_json(HP);egf=next(row for row in read_json(EP)['timepoints'] if row['hours']==1)
    hfold=2**hgf['pERK_log2_HGF_minus_PBS'][hgf['rppa_hours'].index(1)]
    tol=1e-9;rhs,prepared,weights,digest=preparation(tol,18)
    def amount(ligand,dose):
        return float(weights@trajectory(rhs,prepared,ligand,dose,[0,60],tol)[:,-1])
    base=amount('HGF',0.);e=amount('E',1.56);target=contrast_target(base,e,hfold,egf['observed_fold'])
    cache={0.:base}
    def residual(fraction):
        if fraction not in cache:
            cache[fraction]=amount('HGF',fraction*40/HGF_MASS)
        return (cache[fraction]-target)/(e-base)
    require(residual(0.)<=0<=residual(1.),'The nominal HGF does not bracket the donor signal')
    fraction=brentq(residual,0.,1.,xtol=1e-9)
    require(abs(residual(fraction))<1e-6,'HGF contrast residual exceeds tolerance')
    return dict(fraction=fraction,relative_stimulated_excess=(hfold-1)/(egf['observed_fold']-1),
                hgf_fold=hfold,egf_fold=egf['observed_fold'],vehicle_nmol=base,egf_nmol=e,target_nmol=target,
                hgf_nmol_by_fraction=cache,sbml_sha256=digest,HGF_nominal_ng_ml=40,EGF_nominal_ng_ml=10,
                withdrawal_hours=18,source_sha256={p.name:sha(p) for p in (HP,EP,PLAN,Path(__file__))})


def forecast(grade,withdrawal):
    calibration=read_json(FIT);tol=1e-9 if grade=='tight' else 1e-8
    rhs,prepared,weights,digest=preparation(tol,withdrawal)
    require(digest==calibration['sbml_sha256'],'Forecast changed the donor cell model')
    times=[0,10,30,60,240,480,1440,2880]
    roster=RESULTS/'flat90_gupta_stock_freeze.json';genes=[*read_json(roster)['target_ids'],'DUSP6','MYC']
    ids=[rhs.species.index('m_'+g) for g in genes]
    vehicle=trajectory(rhs,prepared,'HGF',0.,times,tol)
    base_pp=weights@vehicle;base_rna=vehicle[ids]
    def projection(ligand,dose):
        state=trajectory(rhs,prepared,ligand,dose,times,tol)
        pp=weights@state;rna=state[ids]
        require(np.min(rna)>0 and np.min(pp)>0,'Invalid RNA or ERK reporter')
        return dict(rna_log2_vs_vehicle=dict(zip(genes,np.log2(rna/base_rna).tolist())),pERK_nmol=pp.tolist(),
                    pERK_log2_vs_vehicle=np.log2(pp/base_pp).tolist())
    hgf={}
    doses=[1,3,7.5,15,20,30,40] if withdrawal==18 else [20]
    for dose in doses:
        hgf[str(dose)]={model:projection('HGF',dose*f/HGF_MASS) for model,f in [('nominal',1.),('fitted',calibration['fraction'])]}
    return dict(minutes=times,withdrawal_hours=withdrawal,grade=grade,fit_sha256=sha(FIT),roster_sha256=sha(roster),
                sbml_sha256=digest,vehicle_pERK_nmol=base_pp.tolist(),source_sha256=sha(Path(__file__)),
                HGF_ng_ml=hgf,EGF_ng_ml={str(d):projection('E',d*1.56/10) for d in [10,20]})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['fit','standard','tight'])
    parser.add_argument('--withdrawal-hours',type=float,choices=(18,24),default=18)
    args=parser.parse_args()
    if args.mode=='fit':
        save(FIT,fit())
    else:
        save(RESULTS/f'hgf_signal_transfer_{args.withdrawal_hours:g}h_{args.mode}.json.gz',forecast(args.mode,args.withdrawal_hours))
