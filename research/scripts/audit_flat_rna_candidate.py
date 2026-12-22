"""Replay a frozen candidate on prior early reserves, older response panels and its late anchor."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from audit_flat_rna_collateral import panel_statistics
from fit_erk_rna_response import forecast
from fit_flat_rna_precursor import FOCUS
from forecast_flat_rna_promoters import PROTOCOLS
from native_rna_coverage import RESULTS, read, write


def history_summary(genes, observed, models):
    def compare(roster,names):
        errors = {name:{} for name in ['constant',*names]}
        for g in roster:
            target = np.asarray(observed[g]['observed_log2'][1:],float)
            if target.ndim!=1 or not np.isfinite(target).all() or not len(target):
                raise ValueError('Incomplete original scoring roster for '+g)
            errors['constant'][g] = float(np.mean(abs(target)))
            for name in names:
                prediction = np.log2(models[name][g]['rna_fold'][1:])
                if prediction.shape!=target.shape or not np.isfinite(prediction).all():
                    raise ValueError('Invalid forecasts on original scoring clock')
                errors[name][g] = float(np.mean(abs(prediction-target)))
        return dict(genes=roster,per_gene_mae=errors,mae={k:float(np.mean(list(v.values()))) for k,v in errors.items()})
    common = [g for g in genes if models['empirical'].get(g,{}).get('rna_fold') is not None]
    return dict(all_measured=compare(genes,['parent','candidate']),
                empirical_overlap=compare(common,['parent','candidate','empirical']))


def replay(args):
    sbml = args.sbml.read_text()
    digest = sha256(sbml.encode()).hexdigest()
    if digest!=args.sha256:
        raise ValueError('Historical replay requires the frozen candidate SBML')
    reports = {}
    for s in ('GSE69822','GSE53405','GSE6784'):
        previous = read(RESULTS/('flat90_'+s.lower()+'_refinement.json.gz'))
        scores = read(RESULTS/('flat90_'+s.lower()+'_score.json.gz'))
        eligible = scores['summaries']['complete_curve']['genes']
        empirical = (read(RESULTS/'flat90_amit_zeisel_interpolation.json.gz') if s=='GSE6784'
                     else read(RESULTS/'flat90_zeisel_half_linear.json.gz')[s])
        forecasted = forecast(sbml,eligible,s,protocol=PROTOCOLS[s][:3])
        models = dict(candidate=forecasted['models']['erk_gene_gain'],parent=previous['models']['flat90_transient'],
                      empirical=empirical)
        reports[s] = dict(complete=history_summary(eligible,scores['genes'],models),
                          focused=history_summary(sorted(set(eligible)&set(FOCUS)),scores['genes'],models),
                          all_state_precision=forecasted['all_state_precision'])
        print(s,reports[s]['complete']['all_measured']['mae'],flush=True)
    prior = read(RESULTS/'flat90_prior_rna_collateral.json.gz')
    clock = prior['minutes']
    evaluated = forecast(sbml,sorted(prior['models']['flat90-transient']),'existing_panels',protocol=(48,3.12,clock))
    old_models = dict(candidate=evaluated['models']['erk_gene_gain'],parent=prior['models']['flat90-transient'])
    collateral = {}
    for s,contexts in prior['cohorts'].items():
        observed = {}
        for panel in ('broad_rna','e2f_cycle'):
            source = read(RESULTS/(panel+'_'+s.lower()+'_score.json.gz'))
            observed.update({g:r.get('observed_log2') for g,r in source['genes'].items()})
        full_grid = PROTOCOLS[s][2]
        collateral[s] = {}
        for label,groups in contexts.items():
            grid = full_grid[:2] if label=='before_DMSO_9h' else full_grid
            values = {g:[r[full_grid.index(t)] for t in grid] if r is not None else None for g,r in observed.items()}
            collateral[s][label] = {name:panel_statistics(group['genes'],grid,clock,old_models,values)
                                    for name,group in groups.items()}
    prior_late = read(RESULTS/'flat90_transient_development_audit.json.gz')
    observed = prior_late['observed_log2']
    late = forecast(sbml,sorted(observed),'GSE282654')
    candidate = {g:float(np.log2(v['rna_fold'][-1])) for g,v in late['models']['erk_gene_gain'].items()}
    late_groups = {}
    for name,group in prior_late['groups'].items():
        genes = group['genes']
        late_groups[name] = dict(candidate_mae=float(np.mean([abs(candidate[g]-observed[g]) for g in genes])),
                                 parent_mae=group['model_mae']['flat90_transient'],constant_mae=group['constant_mae'])
    return dict(sbml_sha256=digest,old_early_reserves=reports,collateral=collateral,
                collateral_all_state_precision=evaluated['all_state_precision'],late_groups=late_groups,
                late_candidate_log2=candidate,late_all_state_precision=late['all_state_precision'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sbml',type=Path,required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    write(args.output,replay(args))
