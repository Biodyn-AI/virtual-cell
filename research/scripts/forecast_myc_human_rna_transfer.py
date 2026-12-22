"""Transfer an independently measured human MYC RNA chase rate to intact EGF-stimulated cells."""
import argparse
from hashlib import sha256
from math import isclose,log
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from vhcell.myc_transcription import TRANSCRIPTION_LAW
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_kinetics_profiles import apply_turnover
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

FIT=RESULTS/'human_rna_chase_turnover_fit.json.gz'
PLAN=ROOT/'docs/MYC_HUMAN_RNA_TURNOVER_TRANSFER.md'
CLOCKS={'Gross_McLean':[0,60,240,480,1440,2880],
        'Golan':[0,20,40,60,120,240,360,480,720,960,1200,1440,1800,2880],
        'Amit':[0,20,40,60,120,240,480],
        'Zeisel_Carrera':[0,20,30,40,60,90,120,180,240,480]}


def kinetic_variant(parent,factor):
    document=libsbml.readSBMLFromString(parent)
    model=document.getModel()
    birth,loss=(model.getReaction(n) for n in ('vTC100','vTCd100'))
    k=model.getParameter('k2961')
    require(model.getSpecies('m_MYC').getCompartment()=='Cytoplasm'
            and birth.getNumProducts()==loss.getNumReactants()==1
            and birth.getProduct(0).getSpecies()==loss.getReactant(0).getSpecies()=='m_MYC'
            and birth.getProduct(0).getStoichiometry()==loss.getReactant(0).getStoichiometry()==1.
            and libsbml.formulaToL3String(birth.getKineticLaw().getMath())==TRANSCRIPTION_LAW
            and libsbml.formulaToL3String(loss.getKineticLaw().getMath())=='k2961 * m_MYC * Cytoplasm'
            and k is not None and isclose(log(2)/k.getValue()/60,48.,abs_tol=.001),
            'Unexpected native MYC RNA birth, loss or half-life')
    return parent if factor==1. else apply_turnover(parent,{'MYC':('vTC100',)}, {'MYC':factor})


def simulate(strength,tight):
    require(sha(FIT)=='48f1a5587957980e2d3166ae1dde2fa77cf6c64f4edd6006dcaaa0e49aba65aa','MYC calibration changed')
    record=read_json(FIT)['genes']['MYC']['calibration']
    require(record['eligible_for_edit'],'Human MYC rate failed calibration')
    factor=1. if strength=='native' else record['rate_multiplier'][strength]
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    model=kinetic_variant(parent,factor)
    rhs=ConcentrationRHS(model,{g:0. for g in LIGANDS})
    tolerance=1e-9 if tight else 1e-7
    hours=[0,18,20,24,48]
    # These four destructive preparations share the same ligand-free trajectory up to their own exposure time.
    preparations=solve(rhs,rhs.initial_state,np.array(hours)*60,tolerance).y
    rows={g:rhs.species.index(g) for g in ['m_MYC','cMyc','EIF4E']}
    readouts={}
    for hour,cohort in zip(hours[1:],CLOCKS):
        conditions={'EGF':1.56,'PBS':0.} if hour==18 else {'EGF':3.12}
        amounts={}
        for arm,dose in conditions.items():
            initial=add_ligand_bolus(rhs.species,preparations[:,hours.index(hour)],'E',dose)
            states=solve(rhs,initial,CLOCKS[cohort],tolerance).y
            require(all(states[i].min()>0 for i in rows.values()),'Nonpositive simulated MYC or translation factor')
            amounts[arm]={g:states[i].tolist() for g,i in rows.items()}
        readouts[cohort]=dict(withdrawal_hours=hour,dose_nM=conditions,minutes=CLOCKS[cohort],amount_nM=amounts)
    return dict(rate_strength=strength,rate_multiplier=factor,sbml_sha256=sha256(model.encode()).hexdigest(),
                source_sha256=sha(FIT),plan_sha256=sha(PLAN),script_sha256=sha(Path(__file__)),rtol=tolerance,readouts=readouts)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('strength',choices=['native','shrunk','full'])
    cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    save(RESULTS/('human_myc_rna_transfer_'+args.strength+('_tight' if args.tight else '')+'.json.gz'),
         simulate(args.strength,args.tight))
