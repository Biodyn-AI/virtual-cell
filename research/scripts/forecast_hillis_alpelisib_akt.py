"""Forecast whole-cell AKT Ser473/total after alpelisib in an insulin-fed, EGF-challenged culture."""
from hashlib import sha256
from math import isfinite
from pathlib import Path

from fit_starved_akt_dynamic_range import OUT as STARVATION
from forecast_alpelisib_basal_pip3 import FIT, FORECAST as TWO_SOURCE, residual
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

PLAN=ROOT/'docs/HILLIS_ALPELISIB_AKT_TRANSFER_PLAN.md'
OUT=RESULTS/'hillis_alpelisib_planned_s473_forecasts.json.gz'
PDF_SHA='b2b11db0e48058850a4fda1c03892c87dab0a6525e0705cb8c0d53ea410076bd'
CLOCKS=[0,5,1440,2880]


def site_ratios(vehicle, drug):
    values={}
    for label,mono in [('certain',False),('including_mono',True)]:
        fractions=[]
        for source in (vehicle,drug):
            rows=list(zip(source['known_S473_AKT'],source['undetermined_mono_AKT'],source['total_AKT']))
            require(len(rows)==len(source['total_AKT']) and all(all(isfinite(x) for x in r) and r[2]>0 for r in rows),
                    'Incomplete AKT ledger')
            fractions.append([(known+(ambiguous if mono else 0.))/total for known,ambiguous,total in rows])
        v,d=fractions
        require(len(v)==len(d) and all(0<x<=1.000001 for x in [*v,*d]), 'Invalid occupied fractions')
        values[label]=[y/x for x,y in zip(v,d)]
    return values


def forecast():
    import libsbml
    import numpy as np
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import trajectory
    from forecast_accornero_akt import DUAL, AMBIGUOUS, source_ledger
    from forecast_benary_single_cell import kinase_targets
    from forecast_cdkn1b_akt import model_xml
    from forecast_class_i_a66 import class_i_targets
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    xml=model_xml();known=read_json(STARVATION);joint=read_json(TWO_SOURCE)['selected']['midpoint']['row']
    require(sha256(xml.encode()).hexdigest()==known['model_sha256'], 'Changed parent cell')
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    ledger,_=source_ledger(model);activities=class_i_targets(kinase_targets(model)['PI3K'])
    native_receptor=read_json(FIT)['fraction'];storage={}
    for label,baseline,drug_basal,drug_receptor,scale,tol in (
            ('native',1.,1.,native_receptor,1.,1e-8),('tight',1.,1.,native_receptor,1.,1e-9),
            ('half_insulin',1.,1.,native_receptor,.5,1e-8),('higher_insulin',1.,1.,native_receptor,1.5,1e-8),
            ('additional_drug_basal_block',1.,joint['basal'],joint['receptor'],1.,1e-8),
            ('starvation_basal',known['fit']['activity'],1.,native_receptor,1.,1e-8)):
        refs={n:1722.*scale if n=='INS' else 0. for n in LIGANDS}
        rhs=ConcentrationRHS(xml,refs)
        basal=rhs.roadrunner['k1811']*baseline;rhs.roadrunner['k1811']=basal
        ready=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1];insulin=rhs.species.index('INS')
        weights={}
        for name,members in [('known_S473_AKT',DUAL),('undetermined_mono_AKT',AMBIGUOUS),('total_AKT',ledger)]:
            w=np.zeros(len(rhs.species))
            for s in members:w[rhs.species.index(s)]=ledger[s]['volume_liters']
            weights[name]=w
        arms={};ins={}
        for name,dose in [('vehicle',0.),('drug',8.)]:
            for rate,start in activities.values():rhs.roadrunner[rate]=start*residual(dose,drug_receptor)
            rhs.roadrunner['k1811']=basal*residual(dose,drug_basal)
            exposed=solve(rhs,ready.copy(),[0,10],tol).y[:,-1]
            states=trajectory(rhs,exposed,'E',1.56,CLOCKS,tol)
            arms[name]={name:(w@states).tolist() for name,w in weights.items()}
            ins[name]=states[insulin].tolist()
        storage[label]=dict(stock_nmol=arms,ratios=site_ratios(arms['vehicle'],arms['drug']),insulin_nM=ins,
                            residual_drug_receptor=residual(8.,drug_receptor),pretreatment_basal=baseline,
                            drug_basal_residual=residual(8.,drug_basal),insulin_multiplier=scale,tolerance=tol)
    delta=max(abs(v-w) for name,x in storage['native']['ratios'].items() for v,w in zip(x,storage['tight']['ratios'][name]))
    require(delta<1e-5,'Unstable treatment readout')
    return dict(model_sha256=known['model_sha256'],source_sha256={p.name:sha(p) for p in (FIT,TWO_SOURCE,STARVATION,PLAN,Path(__file__))},
                source_pdf_sha256=PDF_SHA,EGF_nM=1.56,drug_uM=8.,minutes=CLOCKS,maximum_solver_difference=delta,arms=storage)


if __name__=='__main__':
    save(OUT,forecast())
