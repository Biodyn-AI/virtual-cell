"""Simulate delayed MYC promoter compensation and enroll the physically separate LJP005 batch."""
import argparse
import csv
import gzip
from hashlib import sha256
from math import log2
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from fit_myc_response_memory import FIT,PLAN
from forecast_benary_single_cell import kinase_targets
from freeze_lincs_drug_dose import DOSES
from freeze_lincs_mek_inhibitors import MINUTES,RESIDUALS
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from simulate_egfr_kinase_block import protein_weights
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

MEMORY='myc_erk_response_memory'


def batch_plates(rows,compounds):
    study={}
    for r in rows:
        plate=r['det_plate'];name=r['pert_iname']
        if not plate.startswith('LJP005_MCF10A_') or name not in {'DMSO',*compounds}:
            continue
        h=int(float(r['pert_time']));well=r['inst_id']
        require(r['cell_id']=='MCF10A' and r['pert_time_unit']=='h' and h in (3,24) and well.startswith(plate+':'),'Inconsistent physical ID')
        p=study.setdefault(plate,dict(hours=h,DMSO=[],drugs={k:{} for k in compounds}))
        require(h==p['hours'],'Mixed exposure clocks on a single plate')
        if name=='DMSO':
            require(well not in p['DMSO'] and r['pert_type']=='ctl_vehicle','Ambiguous vehicle')
            p['DMSO'].append(well)
        else:
            dose=float(r['pert_dose']);d=str(dose)
            require(r['pert_id']==compounds[name] and r['pert_type']=='trt_cp' and r['pert_dose_unit']=='um'
                    and dose in DOSES and d not in p['drugs'][name],'Wrong drug or repeated dose')
            p['drugs'][name][d]=well
    return {name:{p:dict(hours=v['hours'],DMSO=v['DMSO'],drug=v['drugs'][name]) for p,v in study.items()} for name in compounds}


def adaptive_cell(xml,fit):
    doc=libsbml.readSBMLFromString(xml);m=doc.getModel()
    scale=m.getParameter('dusp6_activity_scale');concentration=scale.getValue()
    require(concentration==1. and m.getParameter('cycle_response_seconds').getValue()==28800.,'Registered activity scale or delay changed')
    e=m.getSpecies('ppERK').getInitialConcentration();w=fit['weight'];pivot=fit['pivot_nM']
    sp=m.createSpecies();sp.setId(MEMORY);sp.setCompartment('Cytoplasm');sp.setSubstanceUnits(m.getSubstanceUnits())
    sp.setBoundaryCondition(False);sp.setConstant(False);sp.setHasOnlySubstanceUnits(False)
    sp.setInitialConcentration(concentration*(1-w+2*w*e/(pivot+e)))
    for key,value,unit in [('adaptive_myc_erk_weight',w,'dimensionless'),('adaptive_myc_erk_pivot',pivot,scale.getUnits()),
                           ('adaptive_myc_gain',fit['beta'],'dimensionless'),('adaptive_myc_compensation',fit['alpha'],'dimensionless')]:
        par=m.createParameter();par.setId(key);par.setValue(value);par.setConstant(True);par.setUnits(unit)
    function='(1-adaptive_myc_erk_weight+2*adaptive_myc_erk_weight*ppERK/(adaptive_myc_erk_pivot+ppERK))'
    for kind,flux in [('birth',function+'*dusp6_activity_scale'),('loss',MEMORY)]:
        reaction=m.createReaction();reaction.setId(MEMORY+'_'+kind);reaction.setReversible(False)
        reactant=reaction.createProduct() if kind=='birth' else reaction.createReactant()
        reactant.setSpecies(MEMORY);reactant.setStoichiometry(1.);reactant.setConstant(True)
        if kind=='birth':
            reaction.createModifier().setSpecies('ppERK')
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula('Cytoplasm*'+flux+'/cycle_response_seconds'))
    birth=m.getReaction('vTC100')
    for modifier in ('ppERK',MEMORY):
        if modifier not in {x.getSpecies() for x in birth.getListOfModifiers()}:
            birth.createModifier().setSpecies(modifier)
    law=birth.getKineticLaw();original=libsbml.formulaToL3String(law.getMath())
    require(law.setMath(libsbml.parseL3Formula(f'({original})*{function}^adaptive_myc_gain/({MEMORY}/dusp6_activity_scale)^adaptive_myc_compensation'))==0,'Cannot install the delayed response')
    return libsbml.writeSBMLToString(doc)


def forecast(metadata,tight,export):
    fit=read_json(FIT)
    primary=read_json(RESULTS/'lincs_gefitinib_dose_forecast.json.gz')
    require(sha(metadata)==primary['source_sha256'][metadata.name],'Drug metadata changed')
    with gzip.open(metadata,'rt') as f:
        rows=[r for r in csv.DictReader(f,delimiter='\t') if r['det_plate'].startswith('LJP005_MCF10A_')]
    compounds={name:{r['pert_id'] for r in rows if r['pert_iname']==name} for name in ('PD-0325901','trametinib')}
    require(all(len(ids)==1 for ids in compounds.values()),'Ambiguous compound identity')
    ids={n:next(iter(v)) for n,v in compounds.items()}
    plates=batch_plates(rows,ids)
    for drug,wanted in [('trametinib',29),('PD-0325901',35)]:
        p=plates[drug];require(len(p)==6 and sum(len(r['DMSO']) for r in p.values())==142 and sum(len(r['drug']) for r in p.values())==wanted
                              and all('1.11' in v['drug'] for v in p.values()),'Interventional target coverage changed')
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml=adaptive_cell(parent,fit)
    if export:
        export.write_text(xml)
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    rates=kinase_targets(model)['MEK'];tol=1e-9 if tight else 1e-7
    rhs=ConcentrationRHS(xml,{g:{'E':1.56,'INS':861.}.get(g,0.) for g in LIGANDS})
    init=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1]
    genes=primary['gene_to_entrez'];indices=[rhs.species.index('m_'+g) for g in genes]
    weights,_=protein_weights(model,rhs.species)
    curves={};residuals=[1.,*filter(lambda r:r!=1.,RESIDUALS)]
    for u in residuals:
        for coeff,value in rates.values():
            rhs.roadrunner[coeff]=u*value
        y=solve(rhs,init,MINUTES,tol).y
        rna=y[indices];protein=weights['MYC']@y
        require(min(y[rhs.species.index(MEMORY)])>0 and np.min(rna)>0 and np.min(protein)>0,'Invalid feedback state')
        if u==1.:
            ref=rna;pref=protein
        curves[str(u)]=dict(rna_log2_vs_vehicle=dict(zip(genes,np.log2(rna/ref).tolist())),
                            MYC_protein_log2=[log2(a/b) for a,b in zip(protein,pref)],memory_nM=y[rhs.species.index(MEMORY)].tolist())
    return dict(minutes=MINUTES,fit=fit,source_sha256={p.name:sha(p) for p in (metadata,FIT,PLAN,Path(__file__))},gene_to_entrez=genes,
                persistent=primary['persistent'],native_genes=primary['native_genes'],rtol=tol,sbml_sha256=sha256(xml.encode()).hexdigest(),
                plates=plates,brd_ids=ids,by_residual=curves,primary_residual=.1)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('metadata',type=Path);cli.add_argument('--tight',action='store_true')
    cli.add_argument('--export',type=Path);args=cli.parse_args()
    save(RESULTS/('myc_adaptive_ljp005'+('_tight' if args.tight else '')+'.json.gz'),forecast(args.metadata,args.tight,args.export))
