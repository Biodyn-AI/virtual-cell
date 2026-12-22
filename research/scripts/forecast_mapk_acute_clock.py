"""Test whether the native RAF-MEK-ERK reaction cycle can account for rapid EGF activation."""
import argparse
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
import re
from statistics import mean

from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

PLAN = ROOT / 'docs/MAPK_ACUTE_CLOCK_PLAN.md'
DONOR = RESULTS / 'class_i_a66_phosphosignal_transfer.json.gz'
DOSES = (.2, .4, 1., 2.5, 5., 10., 20., 100.)


def reaction_ids():
    return {f'vP{i}' for i in (*range(1, 11), *range(13, 42), *range(64, 70),
                              *range(74, 80), 86, 175, 176, 177)}


def reset_cycle(rr, rates, factor):
    require(isfinite(factor) and factor > 0., 'Invalid reaction time scale')
    for parameter, native in rates.values():
        rr[parameter] = native * factor


def cycle_rates(model):
    import libsbml
    enrolled = reaction_ids()
    rates, outside = {}, set()
    for reaction in model.getListOfReactions():
        name = reaction.getId()
        law = libsbml.formulaToL3String(reaction.getKineticLaw().getMath())
        parameters = set(re.findall(r'\bk[0-9]+\b', law))
        if name in enrolled:
            require(len(parameters) == 1, f'Expected a single native kinetic parameter in {name}: {law}')
            coefficient, = parameters
            value = model.getParameter(coefficient).getValue()
            require(isfinite(value) and value >= 0 and reaction.getNumReactants() > 0 and reaction.getNumProducts() > 0,
                    'Incomplete MAPK reaction ' + name)
            rates[name] = (coefficient, value)
        else:
            outside.update(parameters)
    keys = {p for p, _ in rates.values()}
    require(set(rates) == enrolled and len(keys) == len(enrolled) and not keys & outside, 'MAPK parameter overlap')
    return rates


def experiment(grade, donor_fit=None):
    import libsbml
    import numpy as np
    from scipy.optimize import brentq
    from fit_erk_rna_response import background, solve
    from simulate_egfr_kinase_block import protein_weights
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    signature = sha256(xml.encode()).hexdigest()
    require(signature == read_json(RESULTS / 'class_i_pi3k_a66_lipid_fit.json.gz')['sbml_sha256'], 'Different reference cell')
    tol = {'tight': 1e-9, 'standard': 1e-8}[grade]
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    rhs = ConcentrationRHS(xml, {s: 0. for s in LIGANDS})
    rates = cycle_rates(model)
    weights, selected = protein_weights(model, rhs.species)
    reaction_order = list(rhs.roadrunner.model.getReactionIds())
    phospho_changes = np.zeros(len(reaction_order))
    for i, name in enumerate(reaction_order):
        reaction = model.getReaction(name)
        def counted(participants):
            return sum(s.getStoichiometry() * selected['ppERK'].get(s.getSpecies(), 0) for s in participants)
        phospho_changes[i] = counted(reaction.getListOfProducts()) - counted(reaction.getListOfReactants())
    require(phospho_changes.min() < 0 < phospho_changes.max(), 'Missing ERK gain or loss reaction')
    concentrations = {s: rhs.species.index(s) for s in ('RasT','ppMEK','pERK','ppERK','ppERKnuc')}
    rows = read_json(DONOR)['markers']['ERK_activation']['experiments']
    observed = [v['D-1'] / v['D-0'] for v in rows]
    target = exp(mean(map(log, observed)))

    def prep(factor, minutes):
        reset_cycle(rhs.roadrunner, rates, factor)
        return solve(rhs, rhs.initial_state, [0., minutes], tol).y[:, -1]

    def profile(initial, dose, minutes):
        start = add_ligand_bolus(rhs.species, initial, 'E', dose) if dose else initial
        states = solve(rhs, start, minutes, tol).y
        values = {s + '_free_nM': states[i].tolist() for s, i in concentrations.items()}
        values.update({s: (w @ states).tolist() for s, w in weights.items()})
        require(min(values['ppERK']) >= 0 and min(values['ppERKnuc_free_nM']) >= 0 and np.isfinite(states).all(),
                'Invalid ERK phosphorylation trajectory')
        return values

    trials = {}
    def donor(factor):
        if factor not in trials:
            # Include the 20-minute vehicle pretreatment following the donor's 18-hour withdrawal.
            initial = prep(factor, 1100.)
            points = {a: profile(initial, d, [0., 1.])['ppERK'][-1] for a, d in [('EGF',1.56),('mock',0.)]}
            rhs(0., initial)
            flux = phospho_changes * rhs.roadrunner.model.getReactionRates()
            trials[factor] = dict(amounts=points, fold=points['EGF'] / points['mock'],
                                  prepared_ppERK_nmol=float(weights['ppERK'] @ initial),
                                  gross_gain_nmol_s=float(np.maximum(flux, 0.).sum()),
                                  gross_loss_nmol_s=float(-np.minimum(flux, 0.).sum()))
        return trials[factor]['fold']

    if donor_fit:
        original = read_json(donor_fit)
        require(original['source_sha256'][DONOR.name] == sha(DONOR) and original['sbml_sha256'] == signature,
                'Different calibration source')
        fitted, bracketed = original['fitted_factor'], original['bracketed']
        donor(fitted)
    else:
        grid = [1., 2., 4., 8., 16.]
        for factor in grid:
            donor(factor)
        intervals = [(a,b) for a,b in zip(grid,grid[1:]) if (donor(a)-target)*(donor(b)-target) <= 0]
        bracketed = bool(intervals)
        # Closest-to-native bracket is registered by the ascending candidate grid.
        fitted = brentq(lambda s: donor(s)-target, *intervals[0], xtol=1e-6) if intervals else min(grid,key=lambda s: abs(log(donor(s)/target)))

    designs = {'donor': (1100., [0.,1.56], [0., .5, 1., 2., 5., 10.]),
               'Reddy': (1440., [0.,*DOSES], [i/6 for i in range(9)]),
               'five_minute': (1200., [0.,.156,.78,1.56,3.12,7.8,15.6], [0.,5.])}
    profiles = {}
    for name, factor in [('native',1.), ('candidate',fitted)]:
        profiles[name] = {}
        for assay,(withdrawal,doses,minutes) in designs.items():
            initial = prep(factor, withdrawal)
            profiles[name][assay] = {str(d): profile(initial,d,minutes) for d in doses}
    paths = [PLAN, DONOR, Path(__file__)]
    if donor_fit:
        paths.append(donor_fit)
    return dict(grade=grade, tolerance=tol, target=target, observations=observed, fitted_factor=fitted,
                bracketed=bracketed, trials=trials, rates=rates, designs=designs, profiles=profiles,
                protein_observer_units='nmol per modeled cell; free species in nM',
                sbml_sha256=signature, source_sha256={p.name: sha(p) for p in paths})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--grade', choices=['standard', 'tight'], required=True)
    cli.add_argument('--donor-fit', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    save(args.output, experiment(args.grade, args.donor_fit))
