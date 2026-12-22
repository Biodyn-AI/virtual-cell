"""Use a two-collection human RNA donor to constrain an ERK-dependent MYC production term."""
import argparse
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import median

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from forecast_benary_single_cell import kinase_targets
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from simulate_egfr_kinase_block import protein_weights
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

DONOR=RESULTS/'benary_single_cell_external_score.json.gz'
NATIVE=RESULTS/'benary_single_cell_native_tight.json.gz'
BROAD=RESULTS/'lincs_mek_kinase_forecast_tight.json.gz'
PLAN=ROOT/'docs/MYC_ERK_SYNTHESIS_TRANSFER_PROTOCOL.md'


def multiplier(erk,pivot,fraction):
    require(erk>=0 and pivot>0 and 0<=fraction<=1,'Invalid ERK activity or mixture')
    return 1-fraction+fraction*2*erk/(pivot+erk)


def implied_fraction(ratio,treated,control,pivot):
    require(ratio>0 and treated<control,'Uninformative donor contrast')
    difference=1-multiplier(treated,pivot,1)-ratio*(1-multiplier(control,pivot,1))
    require(difference>0,'Incompatible kinase activities')
    return min(1.,max(0.,(1-ratio)/difference))


def calibration():
    baseline=read_json(NATIVE)['arms_nM'];reference=baseline['EGF_1.0'];inhibited=baseline['MEK_0.1']
    pivot=reference['ppERK'][0]
    measured=read_json(DONOR)['observations']['MEK']['median_ratio']['MYC']
    samples=[]
    for idx,clock in enumerate(measured,1):
        require(clock['eligible'] and len(clock['replicates'])==2,'Incomplete donor MYC measurements')
        for rep,value in enumerate(clock['replicates'],1):
            ratio=2**value*reference['MYC'][idx]/inhibited['MYC'][idx]
            w=implied_fraction(ratio,inhibited['ppERK'][idx],reference['ppERK'][idx],pivot)
            samples.append(dict(replicate=rep,hours_after_inhibitor=[5,15][idx-1],implied_weight=w,observed_log2=value))
    return pivot,median(r['implied_weight'] for r in samples),samples


def edit(xml,pivot,weight):
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    reaction=model.getReaction('vTC100')
    require(reaction.getNumProducts()==1 and reaction.getProduct(0).getSpecies()=='m_MYC','MYC production identity')
    unit=model.getParameter('dusp6_activity_scale').getUnits()
    for name,value,units in [('myc_erk_pivot',pivot,unit),('myc_erk_weight',weight,'dimensionless')]:
        p=model.createParameter();p.setId(name);p.setUnits(units);p.setValue(value);p.setConstant(True)
    if 'ppERK' not in {s.getSpecies() for s in reaction.getListOfModifiers()}:
        reaction.createModifier().setSpecies('ppERK')
    law=reaction.getKineticLaw();base=libsbml.formulaToL3String(law.getMath())
    formula=f'({base})*(1-myc_erk_weight+2*myc_erk_weight*ppERK/(myc_erk_pivot+ppERK))'
    require(law.setMath(libsbml.parseL3Formula(formula))==0,'Could not write MYC kinetic law')
    return libsbml.writeSBMLToString(document)


def forecast(strength,tight,export):
    require(sha(BROAD)=='bb230a66b88d49b7fd9cdbb6ff1490172108c59e6ff6db389964d7baf85e8041','MEK enrollment changed')
    grid=read_json(BROAD);pivot,w,cal=calibration()
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    w*=1. if strength=='full' else .5
    xml=edit(parent,pivot,w)
    if export:
        export.write_text(xml)
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    rates=kinase_targets(model)['MEK']
    tol=1e-9 if tight else 1e-7
    cohorts={}
    for study in ('lincs','benary','carrera','gross_mclean'):
        ligands={g:({'E':1.56,'INS':861.}.get(g,0.) if study=='lincs' else 0.) for g in LIGANDS}
        rhs=ConcentrationRHS(xml,ligands)
        names=['m_MYC','ppERK','ppERKnuc']
        ids=[rhs.species.index(g) for g in names]
        weights,_=protein_weights(model,rhs.species)
        prep_minutes={'lincs':1440,'benary':2880,'carrera':2880,'gross_mclean':1080}[study]
        initial=solve(rhs,rhs.initial_state,[0,prep_minutes],tol).y[:,-1]
        if study=='benary':
            initial=solve(rhs,add_ligand_bolus(rhs.species,initial,'E',1.17),[0,900],tol).y[:,-1]
        treated={};clocks={'lincs':grid['minutes'],'benary':[0,300,900],'carrera':[0,30,90,180],'gross_mclean':[0,60,240,480,1440]}[study]
        conditions=(grid['residuals'] if study=='lincs' else [1.,.1,0.] if study=='benary' else [0.,1.])
        for level in conditions:
            state=initial.copy()
            if study in ('lincs','benary'):
                for rate,value in rates.values():
                    rhs.roadrunner[rate]=value*level
            elif level:
                state=add_ligand_bolus(rhs.species,state,'E',1.56 if study=='gross_mclean' else 3.12)
            y=solve(rhs,state,clocks,tol).y
            quantities={g:y[i].tolist() for g,i in zip(names,ids)}
            quantities['MYC_protein']=(weights['MYC']@y).tolist()
            require(np.min(quantities['MYC_protein'])>0 and np.min(quantities['m_MYC'])>0,'Invalid MYC stock')
            treated[str(level)]=quantities
        reference=treated['1.0' if study in ('lincs','benary') else '0.0']
        curves={key:{g:[log2(a/b) for a,b in zip(row[g],reference[g])] for g in ('m_MYC','MYC_protein')} for key,row in treated.items()}
        cohorts[study]=dict(minutes=clocks,amounts_nM=treated,log2_vs_control=curves)
        if study=='carrera':
            cohorts[study]['EGF_vs_own_zero']={g:[log2(x/treated['1.0'][g][0]) for x in treated['1.0'][g]] for g in ('m_MYC','MYC_protein')}
    return dict(strength=strength,pivot_nM=pivot,weight=w,calibration=cal,rtol=tol,sbml_sha256=sha256(xml.encode()).hexdigest(),
                cohorts=cohorts,source_sha256={p.name:sha(p) for p in (DONOR,NATIVE,BROAD,PLAN,Path(__file__))})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('strength',choices=['full','half']);cli.add_argument('--tight',action='store_true');cli.add_argument('--export',type=Path)
    args=cli.parse_args()
    save(RESULTS/('myc_erk_synthesis_'+args.strength+('_tight' if args.tight else '')+'.json.gz'),forecast(args.strength,args.tight,args.export))
