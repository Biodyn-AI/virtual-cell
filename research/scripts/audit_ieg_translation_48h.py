"""Bounded 48 h feasibility and retrospective Hillis metabolite check for finite translation."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import simulate_ieg_translation_metabolism as finite
from simulate_dusp6_feedback import metabolic_parameters
from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.ieg_translation_demand import integrate_births
from vhcell.ieg_variants import apply_expression_revision
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

MINUTES = np.array([0.,300.,1440.,2880.])


def score_ratios(egf, vehicle, observations):
    """Score only actual experimental hours that both simulated arms attained."""
    scored = {}
    for hour in ('24','48'):
        if hour not in egf or hour not in vehicle:
            continue
        points = {}
        for name, timepoints in observations.items():
            observed = timepoints[hour]['observed_log2']
            ratio = egf[hour][name]/vehicle[hour][name]
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError(f'Nonpositive matched stock ratio for {name} at {hour} h')
            points[name] = dict(predicted_ratio=ratio, observed_ratio=2.**observed,
                                absolute_log2_error=abs(math.log2(ratio)-observed))
        scored[hour] = dict(points=points, mean_absolute_log2_error=
                            sum(p['absolute_log2_error'] for p in points.values())/len(points))
    return scored


def verify_ntp_source(parameters):
    row = finite.core.STOICHIOMETRY[finite.core.STATE_NAMES.index('NTP')]
    if ({r:v for r,v in zip(finite.core.RATE_NAMES,row) if v} != {'NDPK':1} or parameters['NDPK_Vmax'] != 0):
        raise ValueError('The analytical NTP ledger requires zero regeneration')


def pinned_json(name, digest):
    payload = (ROOT/'results'/name).read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f'Source changed: {name}')
    return json.loads(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    obs_sha = '49eb172d42ebca7ff5a93953a2974bcb9922f8be0faa5405d88ac5fb5a84927a'
    fit_sha = '6acf0667cd8e59d86c45450e165993b1719ca322705ca43d8cad52edf538805b'
    observations = pinned_json('egf_glycolysis_metabolomics_score.json',obs_sha)['comparisons']
    frozen = pinned_json('egf_glycolysis_regulation.json',fit_sha)['models']['PKM2_only']
    fraction = frozen['fitted_parameters']['PKM2_effective_capacity_fraction']
    base = ROOT/'results'
    source = (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').read_text()
    dusp6 = Dusp6Memory(**json.loads((base/'dusp6_memory_candidate.json').read_text())['parameters'])
    sbml, _ = apply_expression_revision(build_feedback_sbml(source,dusp6),'myc_only',base)
    ledger, ledger_hash = finite.load_reference_ledger()
    if sha256((ROOT/finite.energy.RAW).read_bytes()).hexdigest() != finite.energy.PINS[finite.energy.RAW]:
        raise ValueError('Metabolic baseline mismatch')
    laws, references, lengths, starts = finite.funding_inputs(sbml,ledger)
    volume = laws['DUSP6']['source_volume_L']
    benchmark = json.loads((base/'myc_only_finite_translation_metabolism.json').read_text())
    rhs = ConcentrationRHS(sbml,{g:0. for g in LIGANDS})
    jacobian = BoundedSparseJacobian(rhs)
    report = dict(signaling_sha256=sha256(sbml.encode()).hexdigest(),reference_ledger_sha256=ledger_hash,
                  observations_sha256=obs_sha,PKM2_fit_sha256=fit_sha,PKM2_fraction=fraction,minutes=MINUTES.tolist(),
                  scope='No refit; matched dose/vehicle 24 and 48 h only; shared vehicle and one-way source',
                  states=len(rhs.species), scenarios={}, source_checks={})
    for arm,dose in [('vehicle',0.),('EGF',1.56)]:
        initial = rhs.initial_state.copy()
        initial[rhs.species.index('E')] = dose
        report['source_checks'][arm] = {}
        for grade,rtol in [('standard',1e-9),('tight',1e-11)]:
            signal = solve_ivp(rhs,(0.,MINUTES[-1]*60.),initial,method='BDF',jac=jacobian,
                               rtol=rtol,atol=1e-14,dense_output=True)
            if not signal.success or signal.t[-1] != MINUTES[-1]*60.:
                raise ValueError('Signaling horizon incomplete')
            sampled = signal.sol(MINUTES*60.)
            if grade == 'standard':
                standard_signal, coarse_states = sampled, {}
            else:
                difference = finite.energy.scaled(np,standard_signal,sampled,1e-9)
                if difference > 1:
                    raise ValueError('Unresolved long-horizon signaling states')
                report['source_checks'][arm]['scaled_state_error'] = difference
            gross = integrate_births(signal.sol,rhs.species,laws,MINUTES*60.,8)
            low = integrate_births(signal.sol,rhs.species,laws,MINUTES*60.,4)
            quad_error = max(float(np.max(np.abs(low[g][1:]/gross[g][1:]-1))) for g in finite.GENES)
            if quad_error > 1e-7:
                raise ValueError('Independent quadrature unresolved')
            report['source_checks'][arm][grade+'_quadrature_error'] = quad_error
            charged,elongated = [sum(gross[g]*references[g]['per_chain'][key] for g in finite.GENES)/volume
                                 for key in ('ATP_to_AMP','GTP_to_GDP')]
            expected_ntp = starts[grade][finite.NAMES.index('NTP')]-elongated
            if np.any(expected_ntp <= 0.):
                raise ValueError(f'Analytical NTP exhaustion before requested horizon: {arm} {expected_ntp}')
            for case,pkm2 in ([('vehicle',None)] if not dose else [('nominal_EGF',None),('PKM2_EGF',fraction)]):
                parameters = metabolic_parameters(pkm2,dose)
                verify_ntp_source(parameters)
                states, checks = finite.funding_simulation(signal,rhs.species,laws,lengths,starts[grade],grade,True,
                                                            minutes=MINUTES,parameters=parameters,max_minutes=2880.)
                meters = max(float(np.max(abs(states[28+i,1:]/gross[g][1:]-1))) for i,g in enumerate(finite.GENES))
                pp = float(np.max(abs(states[27,1:]/charged[1:]-1)))
                ntp = float(np.max(abs(states[finite.NAMES.index('NTP')]-expected_ntp)))
                if meters>1e-5 or pp>1e-5 or ntp>1e-10:
                    raise ValueError(f'Meter, phosphate or finite NTP disagreement: {case}')
                if grade == 'standard':
                    coarse_states[case] = states
                    continue
                errors = [finite.energy.scaled(np,coarse_states[case][:28],states[:28],1e-10),
                          finite.energy.scaled(np,coarse_states[case][28:],states[28:],1e-26)]
                if max(errors)>1:
                    raise ValueError(f'Unresolved metabolic states: {case} {errors}')
                old = np.asarray(benchmark['arms'][arm]['loads']['three_genes']['tight_states'])[:,-1]
                if not pkm2 and not np.allclose(states[:28,1],old[:28],rtol=1e-6,atol=1e-12):
                    raise ValueError('Original nominal five-hour stock mismatch')
                report['scenarios'][case] = dict(funded_through_hours=48.,minimum_currency_M=checks['min_currency_M'],
                    conservation_max_drift_M={g:v['max_abs_drift_M'] for g,v in checks['conservation'].items()},
                    scaled_metabolic_precision=errors,tight_accepted_steps=checks['accepted_steps'],
                    tight_meters_max_relative_error=meters,tight_PPi_max_relative_error=pp,
                    max_analytical_NTP_error_M=ntp,analytical_NTP_M=expected_ntp.tolist(),
                    gross_chain_mol={g:gross[g].tolist() for g in finite.GENES},
                    matched_stocks_M={str(int(t/60)):{g:float(states[finite.NAMES.index(g),j]) for g in observations}
                                      for j,t in enumerate(MINUTES) if t in (1440.,2880.)})
        print(arm,'validated',flush=True)
    ctrl = report['scenarios']['vehicle']['matched_stocks_M']
    report['score'] = {name:score_ratios(report['scenarios'][name]['matched_stocks_M'],ctrl,observations)
                       for name in ('nominal_EGF','PKM2_EGF')}
    historical = {
        'nominal_EGF': ('dusp6_feedback.json','32851ac871c9ad14379d3e1f2ab5cf1f037376194437f4a55fa14468f50d3176'),
        'PKM2_EGF': ('dusp6_feedback_with_pkm2.json','e7e3f1cf1f04f593f1cb62c15ef1c2b8b4a0d4b9ed7c83ede049927b997c9d46')}
    for name,scores in report['score'].items():
        filename,digest = historical[name]
        previous = pinned_json(filename,digest)
        cases = {r['dose_nM']:r['metabolic_states'] for r in previous['cases'] if r['dose_nM'] in (0.,1.56)}
        if previous['metabolic_times_minutes'] != [1440,2880]:
            raise ValueError('Historical DUSP6-only time coordinates differ')
        for index,hour in enumerate(('24','48')):
            matched = {}
            for gene in observations:
                k = previous['metabolic_state_names'].index(gene)
                matched[gene] = cases[1.56][index][k]/cases[0.0][index][k]
                scores[hour]['points'][gene]['previous_DUSP6_only_ratio'] = matched[gene]
            scores[hour]['earlier_DUSP6_only_mae_log2'] = sum(abs(math.log2(v)-observations[g][hour]['observed_log2'])
                                                              for g,v in matched.items())/len(matched)
        report['scenarios'][name]['historical_DUSP6_only_sha256'] = digest
    payload = json.dumps(report,allow_nan=False,separators=(',',':'))+'\n'
    if len(payload.encode())>38000:
        raise ValueError('Compact report exceeds the size budget')
    with args.out.open('x') as stream:
        stream.write(payload)


if __name__ == '__main__':
    main()
