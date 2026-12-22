"""Attenuate only the four native catalytic reactions activating MET-bound Ras at nominal HGF."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import libsbml
import numpy as np
from scipy.optimize import brentq

from fit_erk_rna_response import background,solve
from fit_hgf_signal_availability import FIT,HGF_MASS,preparation,trajectory
from predict_erk_gse282654 import AUDIT
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/HGF_MET_RAS_CATALYSIS_PLAN.md'
CATALYSIS=RESULTS/'met_ras_catalysis_grid_fit.json.gz'


def catalytic_parameters(xml):
    tree=ET.fromstring(xml);params={p.get('id'):float(p.get('value')) for p in tree.findall('.//{*}listOfParameters/{*}parameter')}
    counts=Counter();candidates={}
    for rxn in tree.findall('.//{*}reaction'):
        ids=[v.text.strip() for v in rxn.findall('./{*}kineticLaw//{*}ci') if v.text]
        counts.update(set(ids)&set(params))
        lhs=[v.get('species') for v in rxn.findall('./{*}listOfReactants/{*}speciesReference')]
        rhs=[v.get('species') for v in rxn.findall('./{*}listOfProducts/{*}speciesReference')]
        if len(lhs)!=1 or not lhs[0].startswith('pHGF_Met_') or not lhs[0].endswith('_G2_SOS_RasD'):
            continue
        carrier=lhs[0].removesuffix('_RasD')
        if set(rhs)!={carrier,'RasT'}:
            continue
        catalysts=[name for name in ids if name in params]
        require(len(catalysts)==1 and all(float(x.get('stoichiometry','1'))==1 for x in rxn.findall('.//{*}speciesReference')),
                'Ambiguous MET/Ras kinetic parameter or reaction stoichiometry')
        key=catalysts[0]
        candidates[rxn.get('id')]=dict(parameter=key,reference_rate=params[key],substrate=lhs,products=rhs,internalized='Metint_' in carrier)
    require(set(candidates)=={'vRP21_20','vRP21_21','vRP24_20','vRP24_21'} and
            all(r['reference_rate']>0 and counts[r['parameter']]==1 for r in candidates.values()),'Non-unique or changed MET catalytic reactions')
    return candidates


def install(xml,rows,fraction):
    require(0<=fraction<=1,'Invalid residual exchange rate')
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    for row in rows.values():
        p=model.getParameter(row['parameter'])
        require(p.getValue()==row['reference_rate'] and p.setValue(row['reference_rate']*fraction)==0,'MET exchange rate changed')
    return libsbml.writeSBMLToString(doc)


def fit():
    donor=read_json(FIT);rhs,_,weights,digest=preparation(1e-9,18)
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(digest==donor['sbml_sha256'],'Different one-hour donor background')
    rows=catalytic_parameters(parent);observed=donor['relative_stimulated_excess'];values={}
    def mismatch(fraction):
        if fraction not in values:
            for r in rows.values():
                rhs.roadrunner[r['parameter']]=r['reference_rate']*fraction
            ready=solve(rhs,rhs.initial_state,[0,1080],1e-9).y[:,-1]
            pp={arm:float(weights@trajectory(rhs,ready,l,d,[0,60],1e-9)[:,-1]) for arm,l,d in
                [('PBS','HGF',0.),('E','E',1.56),('HGF','HGF',40/HGF_MASS)]}
            require(pp['E']>pp['PBS'],'EGF donor lacks positive excess')
            values[fraction]=dict(pERK_nmol=pp,relative_excess=(pp['HGF']-pp['PBS'])/(pp['E']-pp['PBS']))
        return values[fraction]['relative_excess']-observed
    # Check the interior explicitly because the two connected kinase pathways need not respond monotonically.
    grid=np.linspace(0.,1.,9)
    errors=[mismatch(float(f)) for f in grid]
    brackets=[(float(a),float(b)) for a,b,lo,hi in zip(grid[:-1],grid[1:],errors[:-1],errors[1:]) if lo*hi<=0]
    require(len(brackets)<=1,'Multiple MET catalytic solutions require separate forecasts')
    fraction=brentq(mismatch,*brackets[0],xtol=1e-8) if brackets else None
    if fraction is not None:
        require(abs(mismatch(fraction))<1e-6,'MET catalytic fit missed donor')
    return dict(fraction=fraction,calibration_bracketed=fraction is not None,observed_relative_excess=observed,donor_sha256=sha(FIT),
                samples=values,reactions=rows,parent_sbml_sha256=digest,plan_sha256=sha(PLAN),script_sha256=sha(Path(__file__)),
                sbml_sha256=sha256(install(parent,rows,fraction).encode()).hexdigest() if fraction is not None else None)


def forecast(withdrawal,export):
    calibration=read_json(CATALYSIS)
    require(calibration['calibration_bracketed'],'The one-hour donor does not admit a catalytic fit')
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml=install(parent,catalytic_parameters(parent),calibration['fraction'])
    require(sha256(xml.encode()).hexdigest()==calibration['sbml_sha256'],'MET cell identity changed')
    if export:
        export.write_text(xml)
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    rhs=ConcentrationRHS(xml,{k:0. for k in LIGANDS});ready=solve(rhs,rhs.initial_state,[0,60*withdrawal],1e-9).y[:,-1]
    reporter=np.zeros((2,len(rhs.species)))
    for g,r in read_json(ROOT/AUDIT)['source_erk_species'].items():
        i=rhs.species.index(g);reporter[1,i]=model.getCompartment(r['compartment']).getSize()
        if r['activation_phosphate_ledger_weight']==2:
            reporter[0,i]=reporter[1,i]
    roster=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    genes=[*roster['target_ids'],'DUSP6','MYC'];ids=[rhs.species.index('m_'+g) for g in genes]
    times=[0,10,30,60,240,480,1440,2880];vehicle=trajectory(rhs,ready,'HGF',0.,times,1e-9)
    def observe(ligand,dose):
        y=trajectory(rhs,ready,ligand,dose,times,1e-9)
        p,t=reporter@y
        require(np.min(y[ids])>0 and np.all((p>0)&(p<=t)),'Unphysical molecular observable')
        return dict(rna_log2_vs_vehicle=dict(zip(genes,np.log2(y[ids]/vehicle[ids]).tolist())),
                    pERK_nmol=p.tolist(),total_ERK_nmol=t.tolist(),phospho_fraction=(p/t).tolist())
    doses=[1,3,7.5,15,20,30,40] if withdrawal==18 else [20]
    h={str(d):observe('HGF',d/HGF_MASS) for d in doses}
    e={str(d):observe('E',d*1.56/10) for d in ([10,20] if withdrawal==18 else [20])}
    direct=np.log2(np.array(h['20']['phospho_fraction'])/e['20']['phospho_fraction'])
    return dict(minutes=times,withdrawal_hours=withdrawal,HGF_ng_ml=h,EGF_ng_ml=e,vehicle_pERK_nmol=(reporter[0]@vehicle).tolist(),
                log2_HGF_20_relative_to_EGF_20_phospho_fraction=direct.tolist(),fit_sha256=sha(CATALYSIS),sbml_sha256=calibration['sbml_sha256'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['fit','forecast'])
    parser.add_argument('--withdrawal-hours',type=int,choices=(18,24),default=18);parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.mode=='fit':
        save(CATALYSIS,fit())
    elif read_json(CATALYSIS)['calibration_bracketed']:
        save(RESULTS/f'met_ras_transfer_{args.withdrawal_hours}h_tight.json.gz',forecast(args.withdrawal_hours,args.export))
