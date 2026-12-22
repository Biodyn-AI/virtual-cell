"""Independently check saved treatment stages, RNA transfer and the finite synthesis meters."""
from math import log2
from pathlib import Path

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def check_stage_start(previous, following):
    require(len(previous) == len(following) == 37 and previous[:28] == following[:28]
            and following[28:] == [0.] * 9, 'Changed stock or retained a previous interval meter')


def review():
    paths = {name: RESULTS / ('pi3k_nine_finite_' + name + '.json.gz')
             for name in ('standard','tight','isoform_one')}
    cells = {k: read_json(p) for k,p in paths.items()}
    cell = cells['tight']
    native_paths = {'A66': RESULTS / 'class_i_a66_lipid_transfer_tight.json.gz',
                    'vehicle': RESULTS / 'class_i_pi3k_a66_tight.json.gz'}
    references = {key: read_json(p) for key,p in native_paths.items()}
    errors, conservation, flux_errors = [], [], []
    totals = {}
    for version, candidate in cells.items():
        require(candidate['state_names'] == cell['state_names'] and candidate['units'] == ['M']*28 + ['mol']*9
                and candidate['sbml_sha256'] == cell['sbml_sha256'], 'Inconsistent finite model')
        audits = [candidate['withdrawal_audit']]
        totals[version] = {}
        for arm, pre in candidate['arms'].items():
            check_stage_start(candidate['withdrawal_endpoint'], pre['pretreatment_states'][0])
            audits.append(pre['pretreatment_audit'])
            for sample, trajectory in pre['stimulus'].items():
                states = trajectory['states']
                check_stage_start(pre['pretreatment_states'][-1], states[0])
                require(all(len(t) == 37 and min(t) >= 0. for t in states), 'Invalid finite stock')
                require(all(all(x <= y for x,y in zip(a[28:], b[28:])) for a,b in zip(states,states[1:])),
                        'Gross chain count decreased')
                audits.append(trajectory['audit'])
                if arm in references:
                    reference = references[arm]
                    curve = reference['residuals'][str(candidate['exposures'][arm]['fraction'])][sample]
                    indices = [reference['minutes'].index(t) for t in candidate['minutes']]
                    errors.extend(abs(log2(v / curve[g][i])) for g, rna in trajectory['rna_nM'].items()
                                  for v, i in zip(rna, indices))
            final = pre['stimulus']['EGF']['states'][-1]
            control = candidate['arms']['vehicle']['stimulus']['EGF']['states'][-1]
            totals[version][arm] = {s[:-6]: final[i] / control[i] for i,s in enumerate(candidate['state_names']) if i >= 28}
        for audit in audits:
            conservation.extend(v['max_abs_drift_M'] for v in audit['conservation'].values())
            flux_errors.extend(audit['max_meter_relative_error'].values())
    worse_meter = max(abs(totals['tight'][arm][g]-totals['standard'][arm][g])
                      for arm, ratios in totals['tight'].items() for g in ratios)
    require(max(errors) < 1e-5 and max(conservation) < 1e-12 and max(flux_errors) < 5e-5 and worse_meter < 1e-5,
            'Independent RNA, pool, meter or tolerance verification failed')
    return dict(interval_chain_moles_drug_over_vehicle=totals, maximum_independent_RNA_error_log2=max(errors),
                maximum_conservation_drift_M=max(conservation), maximum_meter_quadrature_relative_error=max(flux_errors),
                maximum_grade_change_in_chain_fold=worse_meter,
                source_sha256={p.name: sha(p) for p in [*paths.values(), *native_paths.values(), Path(__file__)]})


if __name__ == '__main__':
    save(RESULTS / 'pi3k_nine_finite_review.json', review())
