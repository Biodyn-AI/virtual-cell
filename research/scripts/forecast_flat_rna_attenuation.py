"""Run the qualifying upstream-attenuated model for the reserved Amit experiment."""
from hashlib import sha256
import math

from fit_erk_rna_response import forecast
from fit_flat_rna_feedback_attenuation import ARM
from fit_flat_rna_promoters import development_targets
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.flat_rna_promoters import PANEL_SHA, apply_flat_promoters


def pack_forecast(simulation, fit, fit_digest):
    panel = simulation['models']['erk_gene_gain']
    if (simulation['series']!='GSE6784' or simulation['rna_minutes']!=[0,20,40,60,120,240,480]
            or simulation['deprivation_hours']!=24 or simulation['bolus_nM']!=3.12
            or simulation['sbml_sha256']!=fit['sbml_sha256'] or panel.keys()!=development_targets().keys()
            or any(len(r['rna_fold'])!=7 or r['rna_fold'][0]!=1. or
                   not all(math.isfinite(v) and v>0 for v in r['rna_fold']) for r in panel.values())):
        raise ValueError('Unexpected Amit model, roster, or numerical exposure')
    return dict(series='GSE6784',deprivation_hours=24,bolus_nM=3.12,rna_minutes=simulation['rna_minutes'],
                reference='own T0',fit_sha256=fit_digest,sbml_sha256=fit['sbml_sha256'],panel_sha256=PANEL_SHA,
                chosen_factor=fit['chosen_factor'],all_state_precision=simulation['all_state_precision'],models={ARM:panel})


if __name__ == '__main__':
    fit_path = RESULTS/(ARM+'_fit.json.gz')
    fit = read(fit_path)
    if fit['chosen_factor'] is None:
        raise ValueError('No eligible attenuation, leave the Amit cohort reserved')
    parent,_ = combined_model()
    sbml = apply_flat_promoters(parent,fit['gains'])
    simulation = forecast(sbml,sorted(fit['gains']),'GSE6784')
    write(RESULTS/'flat90_gse6784_attenuation.json.gz',pack_forecast(simulation,fit,sha256(fit_path.read_bytes()).hexdigest()))
