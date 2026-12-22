"""Transfer independently measured EGFR sorting fractions to the native surface/endosome reactions."""
import argparse
import csv
import json
import hashlib
import re
from pathlib import Path

import libsbml
import numpy as np

from competitive_erbb_native import RECEPTORS, receptor_ratios
from fit_erk_rna_response import background, solve
from fit_hgf_signal_availability import trajectory
from forecast_accornero_akt import DUAL, LOOP_ONLY
from lineage_clock import save
from predict_erk_gse282654 import AUDIT
from score_flat90_transfer import ROOT, RESULTS, read_json
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def trafficking(ligand, extreme=False):
    recycle={'EGF':.5,'BTC':0. if extreme else .05,'TGF':1. if extreme else .95}[ligand]
    return 2. if ligand=='BTC' else 1., 2.*recycle, 2.*(1.-recycle)


def kinetic_rates(model):
    rates={}
    for i in range(1,9):
        for family,process in [('vRP5','internalize'),('vRP8','recycle'),('vRPd3','degrade'),('vRPd4','degrade')]:
            reaction=model.getReaction(f'{family}_{i}')
            substrate=reaction.getReactant(0).getSpecies()
            if 'EE1' not in substrate or (('int' in substrate) != (process!='internalize')):
                raise ValueError('Unexpected ligand-bound EGFR complex')
            if process!='degrade':
                target=reaction.getProduct(0).getSpecies()
                if target!= (substrate+'int' if process=='internalize' else substrate.removesuffix('int')):
                    raise ValueError('A trafficking reaction changed receptor identity')
            elif reaction.getNumProducts()!=0:
                raise ValueError('The intended degradation reaction retains a product')
            constants=re.findall(r'\bk\d+(?:_\d+)?\b',libsbml.formulaToL3String(reaction.getKineticLaw().getMath()))
            # The vRP5 law contains the Cbl Vmax, its Km, and a linear internalization rate.
            if process=='internalize':
                if len(constants)!=3 or not constants[1].endswith('_2'):
                    raise ValueError('Unexpected saturable internalization law')
                constants=[constants[0],constants[2]]
            if process!='internalize' and len(constants)!=1:
                raise ValueError('Expected a single first-order rate')
            for key in constants:
                if key in rates:
                    raise ValueError('Shared coefficient requires a different perturbation')
                rates[key]=(process,model.getParameter(key).getValue())
    return rates


def hela_ratios(expression,archive):
    # Map independent CCLE RPKM to the existing four-stock expression scale.
    with expression.open() as handle:
        ref={r['']:r for r in csv.DictReader(handle)}
    sources={'MCF7':'MCF7','MDAMB231':'MDA-MB-231','BT474':'BT-474','SKBR3':'SK-BR-3'}
    out={}
    for key,gene in RECEPTORS.items():
        counts={r['sampleId']:r['value'] for r in json.loads((archive/(gene+'.json')).read_text())}
        factors=[float(ref[gene][col])/counts[cell+'_BREAST'] for cell,col in sources.items()
                 if float(ref[gene][col])>0 and counts[cell+'_BREAST']>0]
        hela=counts['HELA_CERVIX']*np.median(factors)
        center=np.mean([np.log1p(float(ref[gene][col])) for col in ('MCF7','BT-474','MDA-MB-231')])
        out[key]=float(np.exp(.5*(np.log1p(hela)-center)))
    return out


def run(expression,line,ccle=None):
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    rhs=ConcentrationRHS(xml,{ligand:0. for ligand in LIGANDS})
    rates=kinetic_rates(model)
    state=rhs.initial_state.copy()
    ratios=hela_ratios(expression,ccle) if line=='HeLa' else receptor_ratios(expression)[line]
    for receptor,ratio in ratios.items():
        for species in (receptor,'m_'+RECEPTORS[receptor]):
            state[rhs.species.index(species)]*=ratio
    prepared=solve(rhs,state,[0,16*60],1e-8).y[:,-1]
    erk=read_json(ROOT/AUDIT)['source_erk_species']
    weights=[]
    for group in ({key for key,rec in erk.items() if rec['activation_phosphate_ledger_weight']==2},DUAL|LOOP_ONLY):
        w=np.zeros(len(rhs.species))
        for key in group:
            compartment=model.getSpecies(key).getCompartment()
            w[rhs.species.index(key)]=model.getCompartment(compartment).getSize()
        weights.append(w)
    clock=list(range(181)); obs=np.array(weights); curves={}
    doses_by_ligand=[('EGF',[5.,1/6.2,100/6.2,1/9.5,100/9.5,15.,16.,25.]),
                     ('BTC',[5.,1/9.5,100/9.5,15.]),('TGF',[5.,25.])]
    if line=='HeLa':
        doses_by_ligand=[('EGF',[100/6.2,100/5.55]),('TGF',[100/5.55]),('TGF_site',[100/5.55])]
    for ligand,doses in doses_by_ligand:
        for extreme in ([False] if ligand=='EGF' or line=='HeLa' else [False,True]):
            rates_fold=(1.,.91/.22,.09/.78) if ligand=='TGF_site' else trafficking(ligand,extreme)
            factors=dict(zip(('internalize','recycle','degrade'),rates_fold))
            for key,(process,rate) in rates.items():
                rhs.roadrunner[key]=rate*factors[process]
            # Each counterfactual gets a matching sham with the same post-starvation sorting rates.
            sham=obs@trajectory(rhs,prepared,'E',0.,clock,1e-8)
            for dose in ([5.] if extreme else doses):
                response=obs@trajectory(rhs,prepared,'E',dose,clock,1e-8)-sham
                curves[f'{ligand}_{dose:.6f}'+('_limit' if extreme else '')]=response.tolist()
    return {'line':line,'minutes':clock,'curves':curves,'receptor_ratios':ratios,'kinetic_rates':rates,
            'species':len(state),'sbml_sha256':hashlib.sha256(xml.encode()).hexdigest()}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('expression',type=Path);p.add_argument('line',choices=('MCF7','T47D','HeLa'));p.add_argument('output',type=Path);p.add_argument('--ccle',type=Path)
    a=p.parse_args(); save(a.output,run(a.expression,a.line,a.ccle))
