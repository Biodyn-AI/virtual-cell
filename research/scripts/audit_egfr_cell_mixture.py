"""Evaluate bulk mixtures of responding and unresponsive cells with receptor-only calibration."""
from math import isfinite,log2
from pathlib import Path
from statistics import mean

import libsbml
import numpy as np

from audit_egfr_ras_input_flux import annotate
from fit_erk_rna_response import background,solve
from score_egfr_kinase_block import HOURS,summarize
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from simulate_egfr_kinase_block import ROSTER,TIMES,adjusted_rates,audited_constants
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def mixture_fraction(untreated,blocked,observed):
    """Minimize absolute receptor fold error. Slopes weight the response fraction for each clock."""
    require(len(untreated)==len(blocked)==len(observed) and len(observed)>0,'Inconsistent receptor clocks')
    pairs=[]
    for u,b,y in zip(untreated,blocked,observed):
        require(all(isfinite(v) for v in (u,b,y)),'Invalid receptor value')
        if b!=u:
            pairs.append(((y-u)/(b-u),abs(b-u)))
    require(bool(pairs),'Cannot infer mixture from coincident receptor curves')
    midpoint=sum(w for _,w in pairs)/2
    cumulative=0.
    for value,weight in sorted(pairs):
        cumulative+=weight
        if cumulative>=midpoint:
            return min(1.,max(0.,value))
    raise AssertionError('Invalid weighted median')


def mixed_log2(unblocked,blocked,fraction):
    return log2((1-fraction)*2**unblocked+fraction*2**blocked)


def evaluate():
    inputs={k:RESULTS/f for k,f in dict(assay='kappler_gefitinib_protein_observations.json',
             array='egfr_kinase_block_gse23135_score.json.gz',rnaseq='egfr_inhibition_24h_rnaseq_score.json.gz',
             grid='egfr_receptor_activity_grid.json.gz').items()}
    measured=read_json(inputs['assay'])
    grid=read_json(inputs['grid'])['models']
    array=read_json(inputs['array'])['assay_scores']['primary']['observed_log2']
    seq=read_json(inputs['rnaseq'])
    finite={g:seq['observed_log2'][g] for g in seq['observed_log2'] if g in seq['predicted_log2']['constant']}
    reference=read_json(ROSTER)
    genes=[*reference['target_ids'],'MYC']
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    rhs=ConcentrationRHS(xml,{s:{'E':1.56,'INS':861.}.get(s,0.) for s in LIGANDS})
    weights,_,exchange=annotate(model,rhs)
    rates,_,_=audited_constants(model)
    indices=[rhs.species.index('m_'+g) for g in genes]
    assay_clocks=[TIMES.index(t) for t in measured['minutes']]
    array_clocks=[TIMES.index(h*60) for h in HOURS]
    record={}
    for rate in (.0004,.000065,0.):
        rhs.roadrunner[exchange]=rate
        for key,v in rates.items():
            rhs.roadrunner[key]=v
        initial=solve(rhs,rhs.initial_state,[0,1440],1e-8).y[:,-1]
        arms={}
        for residual in (0.,.3,1.):
            for key,v in adjusted_rates(rates,list(rates),residual).items():
                rhs.roadrunner[key]=v
            states=solve(rhs,initial.copy(),TIMES,1e-8).y
            arms[residual]=dict(rna=dict(zip(genes,np.log2(states[indices]/initial[indices,None]).tolist())),
                                protein={m:(weights[m]@states/(weights[m]@initial)).tolist() for m in ('pEGFR','ppERK','MYC')})
            if rate==.0004:
                np.testing.assert_allclose(arms[residual]['protein']['ppERK'],grid[f'{residual:g}']['protein_folds']['ppERK'],
                                           atol=1e-8,rtol=1e-6)
        n,b=arms[1.],arms[0.]
        receptor_measured=measured['series']['EGFR_pY1068']['own_T0_fold']
        parts=list(zip([n['protein']['pEGFR'][i] for i in assay_clocks[1:]],
                       [b['protein']['pEGFR'][i] for i in assay_clocks[1:]],receptor_measured[1:]))
        fraction=mixture_fraction(*zip(*parts))
        omissions=[mixture_fraction(*zip(*(parts[:i]+parts[i+1:]))) for i in range(len(parts))]
        mixed=dict(rna={g:[mixed_log2(x,y,fraction) for x,y in zip(n['rna'][g],b['rna'][g])] for g in genes},
                   protein={m:[(1-fraction)*x+fraction*y for x,y in zip(n['protein'][m],b['protein'][m])]
                            for m in n['protein']})
        compare={'mixed':mixed,'homogeneous':arms[.3],'untreated':n,'complete':b}
        proteins={}
        for marker,source in [('pEGFR','EGFR_pY1068'),('ppERK','ppERK'),('MYC','MYC')]:
            obs=measured['series'][source]['own_T0_fold']
            proteins[marker]={}
            for label,arm in compare.items():
                curve=[arm['protein'][marker][i] for i in assay_clocks]
                proteins[marker][label]=dict(fold=curve,mae=mean(abs(a-y) for a,y in zip(curve[1:],obs[1:])))
        array_pred={lab:{g:[r['rna'][g][i] for i in array_clocks] for g in genes} for lab,r in compare.items()}
        array_pred['constant']={g:[0.]*len(HOURS) for g in genes}
        panels={'all':list(reference['target_ids']),'persistent':reference['repeat_misses']}
        array_summary={k:summarize(array_pred,array,p,range(1,len(HOURS))) for k,p in panels.items()}
        seq_summary={}
        clock=TIMES.index(1440)
        for k,roster in {**panels,'MYC':['MYC']}.items():
            usable=[g for g in roster if g in finite]
            seq_summary[k]={lab:dict(n=len(usable),mae=mean(abs(arm['rna'][g][clock]-n['rna'][g][clock]-finite[g])
                                                          for g in usable)) for lab,arm in compare.items()}
        record[f'{rate:g}']=dict(complete_block_fraction=fraction,leave_one_time_fractions=omissions,proteins=proteins,
                                 RNA_array=array_summary,RNA_seq=seq_summary,
                                 per_gene_mixed_RNA_log2=mixed['rna'],mixed_MYC_24h_log2=mixed['rna']['MYC'][clock]-n['rna']['MYC'][clock])
    return dict(minutes=TIMES,records=record,source_sha256={k:sha(p) for k,p in inputs.items()},
                plan_sha256=sha(ROOT/'docs/CELL_MIXTURE_EGFR_PROTOCOL.md'),script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'egfr_cell_mixture_response.json.gz',evaluate())
