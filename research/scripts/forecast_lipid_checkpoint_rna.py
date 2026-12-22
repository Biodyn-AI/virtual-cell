"""Forecast the downstream RNA consequence of engaging a lipid-dependent G1 checkpoint."""
import argparse
from math import log2
from pathlib import Path

import libsbml

from fit_erk_rna_response import background,solve
from forecast_ccne2_medium_release import cdk_rate
from forecast_palbo_synthesis_transfer import build,INPUT
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from score_lincs_prespecified_responses import PALBO,PALBO_SHA
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/LIPID_CHECKPOINT_RNA_TRANSFER_PROTOCOL.md'


def log_ratio(a,b):
    require(len(a)==len(b) and min(a)>0 and min(b)>0,'Invalid contemporaneous stock comparison')
    return [log2(x/y) for x,y in zip(a,b)]


def forecast(strength,tight):
    require(sha(PALBO)==PALBO_SHA,'CDK enrollment changed')
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml,edited=build(parent,strength)
    document=libsbml.readSBMLFromString(xml);rate=cdk_rate(document.getModel())
    genes=[*read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'],'MYC']
    rhs=ConcentrationRHS(xml,{g:0. for g in LIGANDS});tol=1e-9 if tight else 1e-7
    indices=[rhs.species.index('m_'+g) for g in genes]
    starved=solve(rhs,rhs.initial_state,[0,2880],tol).y[:,-1]
    egf=add_ligand_bolus(rhs.species,starved,'E',3.12)
    initial=solve(rhs,egf,[0,540],tol).y[:,-1]
    amounts={};curves={}
    for u in (0.,.5,1.):
        rhs.roadrunner['k320_1']=rate*(1-.9*u)
        if edited:
            rhs.roadrunner[INPUT]=u
        stock=solve(rhs,initial,[0,180,360],tol).y[indices]
        amounts[str(u)]=dict(zip(genes,stock.tolist()))
        curves[str(u)]={g:log_ratio(v,amounts['0.0'][g]) for g,v in amounts[str(u)].items()}
    return dict(minutes_after_inhibition=[0,180,360],hours_before_inhibition=9,strength=strength,
                amounts_nM=amounts,log2_vs_vehicle=curves,rtol=tol,
                sbml_sha256=read_json(PALBO)['numerics'][strength]['sbml_sha256'],palbo_forecast_sha256=PALBO_SHA,
                protocol_sha256=sha(PLAN),script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('strength',choices=['native','shrunk','full'])
    cli.add_argument('--tight',action='store_true');args=cli.parse_args()
    save(RESULTS/('lipid_checkpoint_'+args.strength+('_tight' if args.tight else '')+'.json.gz'),forecast(args.strength,args.tight))
