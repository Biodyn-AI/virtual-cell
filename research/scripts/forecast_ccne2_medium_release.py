"""Freeze complete-medium and CDK4/6-inhibition responses for an independent cell-cycle cohort."""
import argparse
from hashlib import sha256
from math import isclose
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/CCNE2_MEDIUM_RELEASE_PROTOCOL.md'
REG=RESULTS/'flat90_gupta_stock_freeze.json'
HOURS=[0,3,6,9,12,15,24]
GATE='E2F*10/(10+pRB)*200/(200+pRBp)'
CDK_LAW='k320_1 * (pRB / (k320_2 + pRB)) * (Md + Mdp27) * Nucleus'


def cdk_rate(model):
    r=model.getReaction('vC4')
    require(r.getReactant(0).getSpecies()=='pRB' and r.getProduct(0).getSpecies()=='pRBp'
            and libsbml.formulaToL3String(r.getKineticLaw().getMath())==CDK_LAW,'Wrong CDK4/6-dependent Rb conversion')
    return model.getParameter('k320_1').getValue()


def alter_promoter(xml,variant):
    if variant=='native':
        return xml
    require(variant in ('slow','gated'),'Unknown cyclin E2 promoter')
    document=libsbml.readSBMLFromString(xml)
    model=document.getModel()
    fast=model.getParameter('flat_transient_gain_CCNE2')
    require(fast is not None and isclose(fast.getValue(),-.953142132011906,abs_tol=1e-10),'Cyclin E2 fast promoter changed')
    fast.setValue(0.)
    if variant=='gated':
        candidates=[r for r in model.getListOfReactions() if any(p.getSpecies()=='m_CCNE2' for p in r.getListOfProducts())]
        require(len(candidates)==1,'Cyclin E2 requires one resolved birth reaction')
        reaction=candidates[0]
        e2f,rb,rbp=[model.getSpecies(g) for g in ('E2F','pRB','pRBp')]
        require({s.getCompartment() for s in (e2f,rb,rbp)}=={'Nucleus'},'Unexpected gate compartment')
        reference=e2f.getInitialConcentration()*10/(10+rb.getInitialConcentration())*200/(200+rbp.getInitialConcentration())
        for s in (e2f,rb,rbp):
            reaction.createModifier().setSpecies(s.getId())
        law=reaction.getKineticLaw()
        current=libsbml.formulaToL3String(law.getMath())
        require(law.setMath(libsbml.parseL3Formula(f'({current})*({GATE})/{reference:.17g}'))==libsbml.LIBSBML_OPERATION_SUCCESS,
                'Invalid cyclin E2 promoter gate')
    return libsbml.writeSBMLToString(document)


def simulate(variant,tight):
    base,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml=alter_promoter(base,variant)
    document=libsbml.readSBMLFromString(xml)
    k=cdk_rate(document.getModel())
    rhs=ConcentrationRHS(xml,{s:0. for s in LIGANDS})
    roster=read_json(REG)['target_ids']
    outputs={**{g:'m_'+g for g in roster},'MYC_RNA':'m_MYC','MYC_protein':'cMyc',
             **{n:n for n in ['E2F','pRB','pRBp','pRBpp','Md','Mdp27']}}
    rows=[rhs.species.index(s) for s in outputs.values()]
    tolerance=1e-9 if tight else 1e-7
    preparations=[48,60,72]
    starved=solve(rhs,rhs.initial_state,np.array([0,*preparations])*60,tolerance).y
    experiments={}
    for i,h in enumerate(preparations,1):
        # The ligand-free preparations precede any kinase attenuation.
        state=starved[:,i]
        ready=add_ligand_bolus(rhs.species,state,'E',3.12)
        ready=add_ligand_bolus(rhs.species,ready,'INS',1722.)
        arms={}
        for residual in (1.,.1,0.):
            rhs.roadrunner['k320_1']=k*residual
            curve=solve(rhs,ready,np.array(HOURS)*60,tolerance).y[rows]
            minimum=curve.min(axis=1)
            invalid={g:float(v) for g,v in zip(outputs,minimum) if (v<=0 if g in roster or g.startswith('MYC_') else v< -1e-11)}
            require(not invalid and np.isfinite(curve).all(),f'Invalid RNA or signaling amount at {h} h and residual {residual}: {invalid}')
            arms[str(residual)]=dict(zip(outputs,curve.tolist()))
        experiments[str(h)]=arms
    return dict(profile=variant,sbml_sha256=sha256(xml.encode()).hexdigest(),rtol=tolerance,
                hours=HOURS,source_sha256=sha(REG),plan_sha256=sha(PLAN),script_sha256=sha(Path(__file__)),concentration_nM=experiments)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('variant',choices=['native','slow','gated']);cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    save(RESULTS/('ccne2_medium_release_'+args.variant+('_tight' if args.tight else '')+'.json.gz'),
         simulate(args.variant,args.tight))
