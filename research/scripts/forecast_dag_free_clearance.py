"""Test human membrane-DAG disappearance constants in the native full-cell free-DAG sink."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from fit_hgf_signal_availability import trajectory
from forecast_bulk_dag_transfer import contrasts, scenario_path
from forecast_egf_dag_lipid import DAG, dag_projection, verify_moiety
from score_bulk_dag_transfer import REGISTER, comparisons
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN = ROOT / 'docs/DAG_FREE_CLEARANCE_TRANSFER_PLAN.md'
SUPP_SHA = 'f7b0c3ca3805aa7d69b9f274c9d556febfe1e7d84c69050938d641f1ac0e56aa'
RATES = {'single_cell': .0112, 'upper_95': .0141, 'earlier_population': .01823}
CASES = {10: (18, [0., .25, .5, 1., 2.]), 40: (18, [0., 1.]), 20: (48, [0., 540., 720., 900.])}
PATH = RESULTS / 'dag_clearance_transfer_seal.json'


def apply_dag_clearance(model, rate):
    require(rate in RATES.values() and model.getTimeUnits() == 'second', 'Different rate, source or time unit')
    parameter = model.getParameter('k2359')
    reaction = model.getReaction('vPd9')
    users = [r.getId() for r in model.getListOfReactions() if r.getKineticLaw() and
             'k2359' in libsbml.formulaToL3String(r.getKineticLaw().getMath()).split()]
    require(parameter and parameter.getValue() == .0108 and users == ['vPd9'] and reaction.getNumProducts() == 0
            and [r.getSpecies() for r in reaction.getListOfReactants()] == ['DAG']
            and reaction.getReactant(0).getStoichiometry() == 1.
            and libsbml.formulaToL3String(reaction.getKineticLaw().getMath()) == 'k2359 * DAG * Cytoplasm',
            'Native source free-DAG reaction or parameter changed')
    parameter.setValue(rate)


def run(variant):
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    baseline = read_json(scenario_path(18))
    require(sha256(xml.encode()).hexdigest() == baseline['model_sha256'], 'Initial parent XML differs')
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    edges = verify_moiety(model)
    apply_dag_clearance(model, RATES[variant])
    altered = libsbml.writeSBMLToString(document)
    rhs = ConcentrationRHS(altered, {ligand: 0. for ligand in LIGANDS})
    ids = list(rhs.roadrunner.model.getReactionIds())
    gain_ids = [ids.index(k) for k, net in edges.items() if net > 0]
    loss_ids = [ids.index(k) for k, net in edges.items() if net < 0]
    pool_ids = [rhs.species.index(s) for s in sorted(DAG)]
    weights = np.array([model.getCompartment(model.getSpecies(s).getCompartment()).getSize() for s in sorted(DAG)])
    b = baseline['donor']['offsets_nmol_per_cell']
    recorded = {}
    for h in (18, 48):
        prepared = solve(rhs, rhs.initial_state, [0, h * 60], 1e-9).y[:, -1]
        for dose, (hours, minutes) in CASES.items():
            if h != hours:
                continue
            arms = {}
            reference = 'own_0h' if h == 48 else 'matched_vehicle'
            for arm, concentration in [('vehicle', 0.), ('EGF', .156 * dose)]:
                states = trajectory(rhs, prepared, 'E', concentration, minutes, 1e-9)
                projected = dag_projection(dict(zip(sorted(DAG), states[pool_ids] * weights[:, None])))
                production, loss = [], []
                for minute, state in zip(minutes, states.T):
                    derivative = rhs(minute * 60, state)
                    flux = np.asarray(rhs.roadrunner.model.getReactionRates())
                    gain, drain = sum(flux[gain_ids]), sum(flux[loss_ids])
                    require(np.isclose(gain - drain, weights @ derivative[pool_ids], atol=1e-32, rtol=1e-6),
                            'DAG formation and loss fail mass balance')
                    production.append(float(gain))
                    loss.append(float(drain))
                arms[arm] = dict(free=projected['free'].tolist(), total=projected['total'].tolist(),
                                 production_nmol_s=production, loss_nmol_s=loss)
            recorded[str(dose)] = dict(hours=h, minutes=minutes, reference=reference, arms=arms,
                                       model_log2=contrasts(arms, reference, b))
    return dict(variant=variant, rate_per_s=RATES[variant], source_supplement_sha256=SUPP_SHA,
                native_sha256=baseline['model_sha256'], modified_sha256=sha256(altered.encode()).hexdigest(),
                plan_sha256=sha(PLAN), script_sha256=sha(Path(__file__)), cases=recorded)


def output(variant):
    return RESULTS / f'dag_clearance_{variant}_forecast.json.gz'


def registration(supplement):
    require(sha(supplement) == SUPP_SHA and sha(REGISTER) ==
            '9701d34dd2b8b738205c80c110194d0058e8fea2d3c9343a33cf3523bb6232eb', 'Donor or bulk registration differs')
    for v, rate in RATES.items():
        case = read_json(output(v))
        require(case['rate_per_s'] == rate and case['plan_sha256'] == sha(PLAN) and case['script_sha256'] == sha(Path(__file__))
                and set(case['cases']) == {str(d) for d in CASES}, 'Unconfirmed rate, scenarios or plan')
    return dict(forecasts={v: sha(output(v)) for v in RATES}, source_sha256=sha(supplement),
                bulk_seal_sha256=sha(REGISTER), plan_sha256=sha(PLAN), code_sha256=sha(Path(__file__)))


def score_transfer(supplement, seal):
    require(sha(PATH) == seal and read_json(PATH) == registration(supplement), 'Clearance forecasts are unsealed')
    score_path = RESULTS / 'bulk_dag_lipid_transfer_score.json.gz'
    stock = read_json(score_path)
    require(stock['seal_sha256'] == sha(REGISTER), 'Different experimental sources')
    late = stock['long_course']['measurements']
    groups = {'known_10': ('10', stock['known_10ng']['observed_log2'], []),
              'high_dose': ('40', stock['high_dose']['log2_fold'], stock['high_dose']['omit_one'])}
    for name, row in late.items():
        group = row['normalized']
        groups[name] = ('20', group['log2_fold'], group['omitted_log2_folds'])
    report = {}
    for v in RATES:
        arms = read_json(output(v))['cases']
        report[v] = {k: comparisons(obs, arms[d]['model_log2'], omitted) for k, (d, obs, omitted) in groups.items()}
    return dict(transfer=report, native_score_sha256=sha(score_path), seal_sha256=seal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*RATES, 'seal', 'score'))
    parser.add_argument('--supplement', type=Path)
    parser.add_argument('--seal')
    args = parser.parse_args()
    if args.mode in RATES:
        path, body = output(args.mode), run(args.mode)
    elif args.mode == 'seal':
        path, body = PATH, registration(args.supplement)
    else:
        path, body = RESULTS / 'dag_clearance_transfer_score.json.gz', score_transfer(args.supplement, args.seal)
    save(path, body)
    print(sha(path))
