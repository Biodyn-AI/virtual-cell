"""Fit a fixed two-parameter native transcription family on the development RNA series."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from vhcell.broad_rna_promoters import build_broad_rna_sbml, PANEL
from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.ieg_variants import apply_expression_revision
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse
from predict_dusp6_gse282654 import SOURCE
from predict_egf_glycolysis import scaled

RESULTS = ROOT/'results'
TRAIN = RESULTS/'gse69822_regulated_rna_module_impact.json'
TRAIN_SHA = '34856fa6744159af554cc9af0e6ca2c936b986f1ab8d2f5b71f06a1f144a55cd'
FIT = RESULTS/'broad_rna_promoter_fit.json'
MINUTES = [0,15,40,90,180,300]
GRID = list(product((1.,4.,16.,64.), (1.,.25,.0625,0.)))


def selected_sbml():
    source = (ROOT/SOURCE).read_text()
    settings = Dusp6Memory(**json.loads((RESULTS/'dusp6_memory_candidate.json').read_bytes())['parameters'])
    return apply_expression_revision(build_feedback_sbml(source, settings),'myc_only',RESULTS)[0]


def integrate(rhs, rtol):
    times = np.asarray(MINUTES)*60.
    sim = integrate_sparse(rhs,times,relative_tolerance=rtol,absolute_tolerance=1e-14,jacobian_mode='fixed')
    if not sim['success'] or not sim['all_finite'] or not np.array_equal(sim['trajectory'][:,0],times):
        raise ValueError('Incomplete training integration')
    concentrations = sim['trajectory'][:,1:]
    rna = concentrations[:,[rhs.species.index('m_'+g) for g in PANEL]].T
    if rna.min() <= 0:
        raise ValueError('Positive RNA is required on the complete broad panel')
    return np.log2(rna/rna[:,0:1]), concentrations


def main():
    if sha256(TRAIN.read_bytes()).hexdigest() != TRAIN_SHA:
        raise ValueError('Development cohort digest mismatch')
    train = json.loads(TRAIN.read_bytes())
    if train['minutes']!=MINUTES or train['dose_nM']!=1.56:
        raise ValueError('Unexpected development protocol')
    observed = np.log2([train['genes'][g]['observed_fold'] for g in PANEL])
    archive = np.log2([train['genes'][g]['forecast_fold']['myc_only'] for g in PANEL])
    parent = selected_sbml()
    ligands = {name:1.56 if name=='E' else 0. for name in LIGANDS}
    rhs = ConcentrationRHS(parent,ligands)
    forecasts = []
    for odds, fraction in GRID:
        _, edits = build_broad_rna_sbml(parent,odds,fraction)
        # The two edited coefficients per promoter preserve reaction topology.
        # All integrations start at the same stored initial concentration vector.
        for row in edits.values():
            for symbol,value in zip(row['parameter_ids'],row['revised']):
                rhs.roadrunner[symbol] = value
        folds, _ = integrate(rhs,1e-9)
        forecasts.append(folds)
        print(odds, fraction, 'solved',flush=True)
    forecasts = np.asarray(forecasts)
    baseline_discrepancy = float(abs(forecasts[0]-archive).max())
    if baseline_discrepancy > 1e-4:
        raise ValueError('Unable to replay the selected model')
    errors = abs(forecasts - observed)[...,1:]
    penalty = np.array([.002*(np.log2(o)+1.-f) for o,f in GRID])
    def choose(genes,times):
        score = errors[:,genes,:][:,:,times].mean(axis=(1,2)) + penalty
        return int(np.argmin(score))
    genes = np.arange(len(PANEL))
    times = np.arange(len(MINUTES)-1)
    best = choose(genes,times)
    leave_gene = []
    for i,gene in enumerate(PANEL):
        winner = choose(genes[genes!=i],times)
        leave_gene.append(dict(gene=gene,parameters=GRID[winner],heldout_mae_log2=float(errors[winner,i].mean())))
    early = choose(genes,times[:3])
    odds,fraction = GRID[best]
    variant, edits = build_broad_rna_sbml(parent,odds,fraction)
    serialized = ConcentrationRHS(variant,ligands)
    coarse_fold, coarse = integrate(serialized,1e-9)
    tight_fold, tight = integrate(serialized,1e-11)
    convergence = scaled(np,coarse,tight,1e-9)
    fit_replay = float(abs(tight_fold-forecasts[best]).max())
    if convergence>1 or fit_replay>1e-5:
        raise ValueError(f'Full-state precision or fit replay: {convergence} {fit_replay}')
    report = dict(training_input_sha256=TRAIN_SHA,selected_sbml_sha256=sha256(parent.encode()).hexdigest(),
        candidate_sbml_sha256=sha256(variant.encode()).hexdigest(),minutes=MINUTES,genes=list(PANEL),
        parameters=dict(foxo_odds=odds,inducible_fraction=fraction),edits=edits,
        all_state_scaled_error=convergence,maximum_fit_replay_difference_log2=fit_replay,
        maximum_selected_archive_difference_log2=baseline_discrepancy,
        grid_scores=[dict(foxo_odds=o,inducible_fraction=f,training_mae_log2=float(e.mean()),penalty=float(p))
                     for (o,f),e,p in zip(GRID,errors,penalty)],
        macro_mae_log2=dict(selected=float(errors[0].mean()),candidate=float(errors[best].mean()),
                            constant=float(abs(observed[:,1:]).mean()),
                            previous_observed=float(abs(np.diff(observed,axis=1)).mean())),
        genes_held_out=leave_gene,leave_one_gene_out_mae_log2=float(np.mean([r['heldout_mae_log2'] for r in leave_gene])),
        early_fit_late_score=dict(parameters=GRID[early],training_minutes=MINUTES[1:4],test_minutes=MINUTES[4:],
            candidate=float(errors[early,:,3:].mean()),selected=float(errors[0,:,3:].mean()),constant=float(abs(observed[:,4:]).mean())),
        per_gene={g:dict(candidate_fold=(2.**tight_fold[i]).tolist(),candidate_mae_log2=float(errors[best,i].mean()),
                         selected_mae_log2=float(errors[0,i].mean()),constant_mae_log2=float(abs(observed[i,1:]).mean()))
                  for i,g in enumerate(PANEL)})
    with FIT.open('x') as f:
        json.dump(report,f,allow_nan=False,separators=(',',':'));f.write('\n')
    print('Locked parameters', report['parameters'], report['macro_mae_log2'], flush=True)


if __name__=='__main__':
    main()
