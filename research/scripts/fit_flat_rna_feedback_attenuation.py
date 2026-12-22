"""Screen one upstream-gain attenuation factor using only the matched development endpoint."""
from hashlib import sha256
from statistics import mean

import numpy as np

from audit_flat_rna_feedback import GROUPS
from fit_erk_rna_response import forecast, solve
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.flat_rna_promoters import apply_flat_promoters, gain_id
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

UPSTREAM = GROUPS['erk_cascade']
FACTORS = [0.,1/32,1/16,*[i/8 for i in range(1,9)]]
ARM = 'flat90_erk_attenuated'


def choose_factor(records, parent_dusp6, fitted_mae_limit, other_mae_limit):
    eligible = [r['factor'] for r in records if r['factor']>0 and abs(r['dusp6_log2']-parent_dusp6)<=.10
                and r['minimum_upstream_abs_log2']>.001 and r['new_rna_mae']<=fitted_mae_limit
                and r['other_rna_mae']<=other_mae_limit]
    return max(eligible,default=None)


def run():
    fit_path = RESULTS/'flat90_full_fit.json.gz'
    fit_digest = sha256(fit_path.read_bytes()).hexdigest()
    if fit_digest != '4ef22ae404d9d5e1a64666c013c4e0086e6cde8a4abf99f9e0a48d6619663425':
        raise ValueError('Unexpected developmental full-strength calibration')
    original = read(fit_path)
    prior = read(RESULTS/'flat90_development_audit.json.gz')
    parent,_ = combined_model()
    original_sbml = apply_flat_promoters(parent,original['gains'])
    if sha256(original_sbml.encode()).hexdigest() != original['sbml_sha256']:
        raise ValueError('Full-strength model identity changed')
    rhs = ConcentrationRHS(original_sbml,dict.fromkeys(LIGANDS,0.))
    observed = prior['observed_log2']
    genes = sorted(observed)
    indices = [rhs.species.index('m_'+gene) for gene in genes]
    fitted = prior['groups']['newly_fitted']
    others = prior['groups']['unchanged_promoter_laws']
    parent_dusp = prior['predicted_log2']['mixed_cycle_parent']['DUSP6']
    fitted_limit = fitted['model_mae']['flat90_shrunk']
    other_limit = others['model_mae']['flat90_full']
    records = []
    for factor in FACTORS:
        for gene in UPSTREAM:
            rhs.roadrunner[gain_id(gene)] = factor*original['gains'][gene]
        initial = preincubate(rhs,18*3600,rtol=1e-9,atol=1e-14).y[:,-1]
        egf = solve(rhs,add_ligand_bolus(rhs.species,initial,'E',1.56),[0,1440],1e-9).y[indices,-1]
        pbs = solve(rhs,initial,[0,1440],1e-9).y[indices,-1]
        prediction = dict(zip(genes,map(float,np.log2(egf/pbs))))
        if not np.isfinite(list(prediction.values())).all():
            raise ValueError('Unresolved matched RNA ratio')
        row = dict(factor=factor,dusp6_log2=prediction['DUSP6'],
                   minimum_upstream_abs_log2=min(abs(prediction[g]) for g in UPSTREAM),
                   new_rna_mae=mean(abs(observed[g]-prediction[g]) for g in fitted['genes']),
                   other_rna_mae=mean(abs(observed[g]-prediction[g]) for g in others['genes']),
                   predicted_log2=prediction)
        records.append(row)
        print({k:v for k,v in row.items() if k!='predicted_log2'},flush=True)
    endpoint_replay = max(abs(records[-1]['predicted_log2'][g]-prior['predicted_log2']['flat90_full'][g]) for g in genes)
    if endpoint_replay > 1e-4:
        raise ValueError('Full-gain development anchor failed replay')
    chosen = choose_factor(records,parent_dusp,fitted_limit,other_limit)
    report = dict(arm=ARM,series='GSE282654',fit_sha256=fit_digest,upstream=UPSTREAM,
                  parent_dusp6=parent_dusp,new_rna_mae_limit=fitted_limit,other_rna_mae_limit=other_limit,
                  screen=records,chosen_factor=chosen,full_endpoint_replay_error=endpoint_replay)
    if chosen is not None:
        gains = dict(original['gains'])
        for gene in UPSTREAM:
            gains[gene] *= chosen
        sbml = apply_flat_promoters(parent,gains)
        audit = forecast(sbml,genes,'GSE282654')
        screened = next(r for r in records if r['factor']==chosen)
        discrepancy = max(abs(np.log2(audit['models']['erk_gene_gain'][g]['rna_fold'][-1])-
                              screened['predicted_log2'][g]) for g in genes)
        if discrepancy > 1e-4:
            raise ValueError('Serialized attenuated model failed matched RNA replay')
        report.update(gains=gains,sbml_sha256=audit['sbml_sha256'],all_state_precision=audit['all_state_precision'],
                      serial_rna_replay_error=discrepancy,training_series='GSE282654',strength=1.,
                      quarantined=original['quarantined'])
    return report


if __name__ == '__main__':
    write(RESULTS/(ARM+'_fit.json.gz'),run())
