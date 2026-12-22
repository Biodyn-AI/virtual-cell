"""Check whole-cell feedback onto previously regulated RNAs in the 24h development assay."""
import argparse
import math
from pathlib import Path
from statistics import mean

from fit_flat_rna_promoters import PANEL_FILE, STRENGTH, TRAIN_FILE, development_targets
from fit_erk_rna_response import forecast
from fit_flat_rna_transient import ARM as TRANSIENT_ARM
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.flat_rna_promoters import apply_flat_promoters


def group_errors(genes, observed, predictions):
    genes = sorted(genes)
    return dict(genes=genes,n=len(genes),constant_mae=mean(abs(observed[g]) for g in genes),
                model_mae={a:mean(abs(rows[g]-observed[g]) for g in genes) for a,rows in predictions.items()})


def summary(work, *, refinement=False):
    panel = development_targets()
    prior = read(RESULTS/PANEL_FILE)['groups']
    measurements = read(RESULTS/TRAIN_FILE)['genes']
    resolved = set(prior['all_eligible']['genes']) - {'CDH1'}
    observed = {g:measurements[g]['observed_log2'] for g in resolved}
    arms = [*STRENGTH,TRANSIENT_ARM] if refinement else list(STRENGTH)
    outputs = {arm:read(work/('training_'+arm+'.json.gz')) for arm in arms}
    predictions = {'mixed_cycle_parent':prior['all_eligible']['joint_log2']}
    for arm,record in outputs.items():
        predictions[arm] = {g:math.log2(r['rna_fold'][-1]) for g,r in record['models']['erk_gene_gain'].items()}
        fit = read(RESULTS/(arm+'_fit.json.gz'))
        if arm == TRANSIENT_ARM:
            # The conditional two-timescale estimate has a tighter matched late
            # anchor than needed for interpreting its much larger transfer errors.
            discrepancy = max(abs(.5*v-predictions[arm][g]) for g,v in panel.items() if v is not None)
            bound = .02
        else:
            discrepancy = max(abs(fit['predicted_log2'][g]-predictions[arm][g]) for g in panel)
            bound = 1e-4
        if record['sbml_sha256'] != fit['sbml_sha256'] or discrepancy > bound:
            raise ValueError('Coupled, serialized development forecast failed calibration replay')
    groups = {'all_resolved':resolved,'newly_fitted':resolved&set(panel),'unchanged_promoter_laws':resolved-set(panel),
              'previous_20':prior['prior_20']['genes'],'previous_4':prior['four_cell_cycle_training_genes']['genes'],
              'immediate_early':['DUSP6','FOS','MYC']}
    excluded = {g:(['CDH1/FZR1 alias'] if g=='CDH1' else r['reasons']) for g,r in measurements.items() if g not in resolved}
    return dict(series='GSE282654', endpoint='24h matched EGF/PBS',fit_data=True,excluded=excluded,
                groups={name:group_errors(gs,observed,predictions) for name,gs in groups.items()},
                predicted_log2=predictions,observed_log2=observed,
                all_state_precision={a:r['all_state_precision'] for a,r in outputs.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=[*STRENGTH,TRANSIENT_ARM,'summarize','summarize-refinement'])
    p.add_argument('--work',type=Path,required=True)
    args = p.parse_args()
    if args.operation == 'summarize-refinement':
        write(RESULTS/'flat90_transient_development_audit.json.gz',summary(args.work,refinement=True))
    elif args.operation == 'summarize':
        write(RESULTS/'flat90_development_audit.json.gz',summary(args.work))
    else:
        parent,_ = combined_model()
        fit = read(RESULTS/(args.operation+'_fit.json.gz'))
        sbml = apply_flat_promoters(parent,fit['gains'],transient=fit.get('transient_gains'))
        eligible = read(RESULTS/PANEL_FILE)['groups']['all_eligible']['genes']
        write(args.work/('training_'+args.operation+'.json.gz'),forecast(sbml,eligible,'GSE282654'))
