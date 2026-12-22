"""Replay two FOXO-responsive RNA targets in the Kiselev culture protocol."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
from fit_erk_rna_response import background, solve
from fit_foxo_class_i_targets import OUTPUT, TARGETS, apply_foxo_targets
from forecast_benary_single_cell import kinase_targets
from forecast_class_i_a66 import CLOCKS, GENE_IDS, class_i_targets, forecast
from score_class_i_a66_rna import FIT, MINUTES, projection, summarize
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def replay(tol):
    donor=read_json(OUTPUT);parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml=apply_foxo_targets(parent,donor)
    require(sha256(xml.encode()).hexdigest()==donor['sbml_sha256'],'Different experimental FOXO model')
    doc=libsbml.readSBMLFromString(xml);params=class_i_targets(kinase_targets(doc.getModel())['PI3K'])
    rhs=ConcentrationRHS(xml,{n:0. for n in LIGANDS})
    prep=solve(rhs,rhs.initial_state,[0,18*60],tol).y[:,-1]
    genes=[*read_json(GENE_IDS)['target_ids'],'MYC','DUSP6']
    indices={g:rhs.species.index('m_'+g) for g in genes}
    indices.update({s:rhs.species.index(s) for s in ('FOXOnuc','pFOXO','PIP3','ppERK')})
    context=(rhs,prep,params,indices,{},donor['sbml_sha256'])
    fraction=read_json(FIT)['fraction']
    vehicle=forecast(context,1.,tol);drug=forecast(context,fraction,tol)
    previous=RESULTS/'class_i_a66_rna_transfer.json.gz';primary=read_json(previous)
    predicted={g:projection(vehicle,drug,CLOCKS,g) for g in genes}
    scores={}
    for normalization,obs in primary['observations'].items():
        scores[normalization]={}
        for contrast in ('own_baseline','direct','late_vs_inhibitor_only'):
            def series(r):
                values=r[contrast]
                return values if isinstance(values,list) else [values]
            truth={g:series(obs[g]) for g in TARGETS}
            scores[normalization][contrast]={k:summarize(truth,{g:series(v[g]) for g in TARGETS})
                                             for k,v in [('native',primary['forecasts']['lipid_fit']),('candidate',predicted)]}
    return dict(minutes=CLOCKS,rna_minutes=MINUTES,rtol=tol,source_sha256={p.name:sha(p) for p in (FIT,OUTPUT,previous,Path(__file__))},
                sbml_sha256=donor['sbml_sha256'],rna=predicted,scores=scores,
                exposures={'vehicle_pretreatment':vehicle,'A66_pretreatment':drug},fraction=fraction)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--grade',choices=['standard','tight'],required=True)
    args=cli.parse_args();save(RESULTS/('foxo_class_i_kiselev_'+args.grade+'.json.gz'),replay(1e-9 if args.grade=='tight' else 1e-7))
