"""Seal transcriptional and protein responses to native ERBB2-containing kinase inhibition."""
import csv
from pathlib import Path
import re

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from simulate_egfr_kinase_block import OBS, ROSTER, TIMES, adjusted_rates, protein_weights
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

FORECAST=RESULTS/'her2_kinase_block_forecast.json.gz'
PLAN=ROOT/'docs/HER2_INHIBITION_RNA_PROTOCOL.md'


def native_her2_rates(model):
    with OBS.open() as stream:
        her2={r['']:int(float(r['E2'])) for r in csv.DictReader(stream,delimiter='\t')}
    constants,targets={},{}
    laws={r.getId():libsbml.formulaToL3String(r.getKineticLaw().getMath()) for r in model.getListOfReactions()}
    for rx in model.getListOfReactions():
        if rx.getNumReactants()!=1 or rx.getNumProducts()!=1:
            continue
        s=rx.getReactant(0).getSpecies()
        if not her2.get(s) or rx.getProduct(0).getSpecies()!='p'+s:
            continue
        match=re.fullmatch(r'(k\d+) \* '+s+r' \* Cytoplasm',laws[rx.getId()])
        require(match is not None,'Unrecognized HER2 kinase reaction '+rx.getId())
        key=match[1]
        require(sum(bool(re.search(r'\b'+key+r'\b',law)) for law in laws.values())==1,'Shared kinase parameter')
        constants[key]=model.getParameter(key).getValue()
        targets[key]=dict(reaction=rx.getId(),unphosphorylated=s,phosphorylated='p'+s,HER2_count=her2[s])
    require({r['unphosphorylated'] for r in targets.values()}=={s+loc for s in ('EE1E2','E2HE3','E2HE4')
              for loc in ('','int')},'Unexpected HER2 dimer coverage')
    return constants,targets


def forecast():
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    constants,targets=native_her2_rates(model)
    rhs=ConcentrationRHS(xml,{s:{'E':1.56,'INS':861.}.get(s,0.) for s in LIGANDS})
    genes=[*read_json(ROSTER)['target_ids'],'MYC']
    indices=[rhs.species.index('m_'+g) for g in genes]
    weights,_=protein_weights(model,rhs.species)
    arms={}
    for tolerance in (1e-8,1e-9):
        for key,value in constants.items():
            rhs.roadrunner[key]=value
        prep=solve(rhs,rhs.initial_state,[0,1440],tolerance).y[:,-1]
        for residual in ((1.,.5,.3,.1,0.) if tolerance==1e-8 else (.1,)):
            for key,value in adjusted_rates(constants,list(constants),residual).items():
                rhs.roadrunner[key]=value
            states=solve(rhs,prep.copy(),TIMES,tolerance).y
            rna=np.log2(states[indices]/prep[indices,None])
            if tolerance==1e-8:
                arms[f'{residual:g}']=dict(rna_log2=dict(zip(genes,rna.tolist())),
                        protein_fold={s:(weights[s]@states/(weights[s]@prep)).tolist() for s in ('MYC','ppERK')})
            else:
                previous=np.array([arms['0.1']['rna_log2'][g] for g in genes])
                difference=float(np.max(np.abs(rna-previous)))
                protein_difference=max(float(np.max(np.abs(weights[s]@states/(weights[s]@prep)-np.array(v))))
                                       for s,v in arms['0.1']['protein_fold'].items())
                require(max(difference,protein_difference)<1e-5,'Independent numerical tolerances disagree')
    egfr=read_json(RESULTS/'egfr_receptor_activity_grid.json.gz')['models']['1']['rna_log2']
    require(all(np.allclose(arms['1']['rna_log2'][g],egfr[g],rtol=1e-6,atol=1e-8) for g in genes),'Untreated replay changed')
    return dict(minutes=TIMES,arms=arms,native_kinases=targets,source_parameters=constants,primary_max_rna_difference=difference,
                primary_max_protein_difference=protein_difference,plan_sha256=sha(PLAN),script_sha256=sha(Path(__file__)),
                roster_sha256=sha(ROSTER),observable_sha256=sha(OBS))


if __name__=='__main__':
    save(FORECAST,forecast())
