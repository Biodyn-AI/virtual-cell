"""Forecast broad HGF RNA responses in the intact MCF10A cell before opening the target readouts."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from fit_erk_rna_response import background,solve
from forecast_myc_erk_synthesis import edit
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_lincs_prespecified_responses import MYC,MYC_SHA
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def forecast(grade):
    roster=RESULTS/'flat90_gupta_stock_freeze.json'
    symbols=[*read_json(roster)['target_ids'],'MYC','DUSP6']
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha(MYC)==MYC_SHA,'MYC calibration changed')
    calibration=read_json(MYC)['variants']['full']
    extension=edit(parent,calibration['pivot_nM'],calibration['weight'])
    times=[0,60,240,480,1440,2880]
    models={}
    for name,xml in [('pol2',parent),('myc_erk',extension)]:
        rhs=ConcentrationRHS(xml,{ligand:0. for ligand in LIGANDS})
        positions=[rhs.species.index('m_'+g) for g in symbols]
        tol=1e-9 if grade=='tight' else 1e-8
        prepared=solve(rhs,rhs.initial_state,[0,1080],tol).y[:,-1]
        quantities={}
        for ligand,dose in [('PBS',0.),('HGF',40/79.7),('E',1.56)]:
            state=prepared.copy() if not dose else add_ligand_bolus(rhs.species,prepared,ligand,dose)
            abundances=solve(rhs,state,times,tol).y[positions]
            require(np.min(abundances)>0,'Undefined RNA abundance')
            quantities[ligand]=abundances
        models[name]=dict(sbml_sha256=sha256(xml.encode()).hexdigest(),
                          log2_vs_pbs={ligand:dict(zip(symbols,np.log2(quantities[ligand]/quantities['PBS']).tolist()))
                                       for ligand in ('HGF','E')})
    require(models['myc_erk']['sbml_sha256']==calibration['sbml_sha256'],'MYC extension differs')
    return dict(grade=grade,minutes=times,withdrawal_minutes=1080,HGF_nM=40/79.7,models=models,
                source_sha256={p.name:sha(p) for p in [MYC,roster,Path(__file__),RESULTS.parent/'docs/HGF_BROAD_RNA_TRANSFER_PROTOCOL.md']})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grade',choices=['standard','tight'])
    args=parser.parse_args()
    save(RESULTS/f'hgf_broad_rna_{args.grade}.json.gz',forecast(args.grade))
