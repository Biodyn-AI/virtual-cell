"""Run nominal HGF, calibrated HGF availability or calibrated MET-bound PLC catalysis through human signaling, expression and nine finite protein costs."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from fit_hgf_signal_availability import FIT,HGF_MASS
from fit_met_plc_catalysis import OUTPUT as PLC_FIT
from fit_met_ras_catalysis import install
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from simulate_egfr_kinase_block import protein_weights,ROSTER
from simulate_mcf10a_gefitinib import funded,restart_ledger,finite
from simulate_mcf10a_kinase_response import observed_chain_costs
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

FIT_SHA='954f96b8a3f8aaa67e9463a82a5e631e8f3aec1755dcf72d154af771a2e64e1e'
PLC_FIT_SHA='de53b9570f5ba0607461c258caf1504118d97a4bda3dfb3eabe86f74606f8023'
MODES=('nominal','calibrated','met-plc')


def concentrations(ng_ml,mode):
    require(len(ng_ml)>0 and np.isfinite(ng_ml).all() and min(ng_ml)>=0 and len(set(ng_ml))==len(ng_ml),'Invalid HGF doses')
    require(mode in MODES and sha(FIT)==FIT_SHA,'Unknown or changed HGF calibration')
    fraction=read_json(FIT)['fraction'] if mode=='calibrated' else 1.
    return [d*fraction/HGF_MASS for d in ng_ml]


def hgf_model(base,profile,mode):
    require(mode in MODES,'Unknown HGF mode')
    require(mode!='met-plc' or profile=='flat90-pol2',
            'MET-bound PLC was calibrated and frozen on flat90-pol2. The RASGRP3 fit uses reduced HGF availability.')
    xml,profile_evidence=build_research_profile(base,profile,RESULTS)
    digest=sha256(xml.encode()).hexdigest()
    expected=read_json(FIT)['sbml_sha256'] if profile=='flat90-pol2' else read_json(RESULTS/'rasgrp3_one_dose_gain.json.gz')['sbml_sha256']
    require(digest==expected,'Different human signaling model')
    if mode=='met-plc':
        require(sha(PLC_FIT)==PLC_FIT_SHA,'Different MET-bound PLC fit')
        fit=read_json(PLC_FIT)
        require(digest==fit['parent_sha256'] and fit['donor_fit_sha256']==FIT_SHA,'Different PLC donor or RNA model')
        xml=install(xml,fit['kinetic_rates'],fit['fraction'])
        require(sha256(xml.encode()).hexdigest()==fit['sbml_sha256'],'Different MET-bound PLC model')
    return xml,profile_evidence


def simulate(doses,minutes,mode,grade,isoform_library,profile='flat90-pol2'):
    nM=concentrations(doses,mode)
    require(len(minutes)>=2 and minutes[0]==0 and np.all(np.diff(minutes)>0) and minutes[-1]<=1440,'Use increasing times from zero through 24 h')
    base=background();xml,profile_evidence=hgf_model(base,profile,mode)
    digest=sha256(xml.encode()).hexdigest()
    ledger,ledger_sha=finite.load_reference_ledger()
    laws,references,lengths,initials=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    costs,evidence=observed_chain_costs(isoform_library,references) if isoform_library else (None,None)
    rhs=ConcentrationRHS(xml,{g:0. for g in LIGANDS});tol=1e-9 if grade=='tight' else 1e-8
    doc=libsbml.readSBMLFromString(xml);weights,_=protein_weights(doc.getModel(),rhs.species)
    genes=[*read_json(ROSTER)['target_ids'],'MYC','DUSP6'];ids=[rhs.species.index('m_'+g) for g in genes]
    prep=solve(rhs,rhs.initial_state,[0,1080],tol,dense=True)
    initial,prep_audit=funded(prep,rhs.species,laws,lengths,initials[grade],grade,[0,1080],chain_costs=costs)
    carried=restart_ledger(initial[:,-1]);arms={}
    for dose,applied in dict([(0.,0.),*zip(doses,nM)]).items():
        start=add_ligand_bolus(rhs.species,prep.y[:,-1],'HGF',applied) if applied else prep.y[:,-1]
        signal=solve(rhs,start,minutes,tol,dense=True)
        stocks,audit=funded(signal,rhs.species,laws,lengths,carried,grade,minutes,chain_costs=costs)
        rna=signal.y[ids];pp=weights['ppERK']@signal.y;myc=weights['MYC']@signal.y
        require(np.min(rna)>0 and np.min(pp)>0 and np.min(myc)>0 and np.min(stocks)>=0,'Undefined molecular observation')
        if dose==0:
            base_rna=rna;base_pp=pp;base_myc=myc
        arms[str(dose)]=dict(input_HGF_nM=applied,rna_log2_vs_vehicle=dict(zip(genes,np.log2(rna/base_rna).tolist())),
                            pERK_fold_vs_vehicle=(pp/base_pp).tolist(),MYC_protein_fold_vs_vehicle=(myc/base_myc).tolist(),
                            states=stocks.T.tolist(),audit=audit)
    return dict(mode=mode,grade=grade,minutes=minutes,withdrawal_hours=18,fit_sha256=PLC_FIT_SHA if mode=='met-plc' else FIT_SHA,sbml_sha256=digest,rna_profile=profile_evidence,
                ledger_sha256=ledger_sha,isoform_evidence=evidence,
                state_names=[*finite.NAMES[:28],*[g+'_meter' for g in lengths]],units=['M']*28+['mol']*9,
                chain_costs=costs or {g:references[g]['per_chain'] for g in lengths},prepared_states=initial[:,-1].tolist(),
                prepared_audit=prep_audit,arms=arms,source_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hgf-ng-ml',type=float,nargs='+',required=True)
    parser.add_argument('--minutes',type=float,nargs='+',default=[0.,60.,240.,1440.])
    parser.add_argument('--mode',choices=MODES,default='nominal',
                        help='calibrated scales free HGF input. met-plc keeps nominal HGF and changes two MET-bound PLC rates in flat90-pol2.')
    parser.add_argument('--grade',choices=['standard','tight'],default='standard')
    parser.add_argument('--rna-regulation',choices=['flat90-pol2','flat90-rasgrp3-hgf'],default='flat90-pol2')
    parser.add_argument('--isoform-library',type=int,choices=[1,2]);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    save(args.output,simulate(args.hgf_ng_ml,args.minutes,args.mode,args.grade,args.isoform_library,args.rna_regulation))
