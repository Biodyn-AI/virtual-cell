"""Simulate the Gross-calibrated MET–PLC cell on the already examined RNA and protein cohorts."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import solve
from fit_hgf_signal_availability import HGF_MASS,trajectory
from fit_met_plc_catalysis import OUTPUT,model_xml
from forecast_accornero_akt import DUAL,AMBIGUOUS,source_ledger
from predict_erk_gse282654 import AUDIT
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def kinetic_state(xml,withdrawal,tol):
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    rhs=ConcentrationRHS(xml,{n:0. for n in LIGANDS})
    start=solve(rhs,rhs.initial_state,[0,withdrawal*60],tol).y[:,-1]
    akt,_=source_ledger(model)
    erk=read_json(ROOT/AUDIT)['source_erk_species']
    groups={'pERK':{k for k,v in erk.items() if v['activation_phosphate_ledger_weight']==2},'total_ERK':set(erk),
            'known_S473_AKT':DUAL,'undetermined_mono_AKT':AMBIGUOUS,'total_AKT':set(akt)}
    weights={}
    for label,species in groups.items():
        w=np.zeros(len(rhs.species))
        for s in species:
            w[rhs.species.index(s)]=model.getCompartment(model.getSpecies(s).getCompartment()).getSize()
        weights[label]=w
    return rhs,start,weights


def run(hours,grade):
    fit=read_json(OUTPUT);xml=model_xml(fit)
    require(sha256(xml.encode()).hexdigest()==fit['sbml_sha256'],'Fitted XML reconstruction changed')
    tol=1e-9 if grade=='tight' else 1e-8
    rhs,prepared,weights=kinetic_state(xml,hours,tol)
    times=[0,10,30,60,240,480,1440,2880] if hours==18 else [0,10,30,60]
    roster=RESULTS/'flat90_gupta_stock_freeze.json'
    genes=[*read_json(roster)['target_ids'],'MYC','DUSP6']
    indices=[rhs.species.index('m_'+g) for g in genes]
    base=trajectory(rhs,prepared,'E',0.,times,tol)
    def project(state):
        require(np.min(state[indices])>0 and np.min(base[indices])>0,'Nonpositive RNA projection')
        return dict(rna_log2_vs_vehicle=dict(zip(genes,np.log2(state[indices]/base[indices]).tolist())),
                    species_groups_nmol={k:(w@state).tolist() for k,w in weights.items()})
    doses=[1,3,7.5,15,30,40] if hours==18 else [20]
    hgf={str(d):project(trajectory(rhs,prepared,'HGF',d/HGF_MASS,times,tol)) for d in doses}
    e=10 if hours==18 else 20
    return dict(minutes=times,withdrawal_hours=hours,grade=grade,fit_sha256=sha(OUTPUT),roster_sha256=sha(roster),
                sbml_sha256=fit['sbml_sha256'],HGF_ng_ml=hgf,EGF_ng_ml={str(e):project(trajectory(rhs,prepared,'E',e*1.56/10,times,tol))},
                vehicle=project(base),scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('hours',type=int,choices=(18,24))
    cli.add_argument('--standard',action='store_true');opts=cli.parse_args()
    grade='standard' if opts.standard else 'tight'
    save(RESULTS/f'met_plc_transfer_{opts.hours}h_{grade}.json.gz',run(opts.hours,grade))
