"""Project EGF and heregulin responses from the integrated SBML cell."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import libsbml
import numpy as np

from competitive_erbb_imoto import MINUTES, LINES
from fit_erk_rna_response import background, solve
from fit_hgf_signal_availability import trajectory
from forecast_accornero_akt import DUAL, LOOP_ONLY, AMBIGUOUS
from predict_erk_gse282654 import AUDIT
from score_flat90_transfer import ROOT, RESULTS, read_json
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


RECEPTORS = dict(E1='EGFR', E2='ERBB2', E3='ERBB3', E4='ERBB4')
COLUMN = dict(MCF7='MCF7', BT474='BT-474', MDAMB231='MDA-MB-231', SKBR3='SK-BR-3', T47D='T47D')


def receptor_ratios(expression):
    with expression.open() as handle:
        rows = {row['']: row for row in csv.DictReader(handle)}
    # Center on the three development stocks. Square root dampens uncertain RNA-to-protein transfer.
    ratios = {}
    available = [line for line, column in COLUMN.items() if column in next(iter(rows.values()))]
    for line in available:
        ratios[line] = {}
        for receptor, gene in RECEPTORS.items():
            logged = {cell: np.log1p(float(rows[gene][COLUMN[cell]])) for cell in available}
            center = np.mean([logged[cell] for cell in LINES[:3]])
            ratios[line][receptor] = float(np.exp(.5 * (logged[line] - center)))
    return ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expression', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stock', choices=('reference', *COLUMN), required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--rna', action='store_true')
    actions.add_argument('--inhibitors', action='store_true')
    args = parser.parse_args()
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    rhs = ConcentrationRHS(xml, {ligand: 0. for ligand in LIGANDS})
    doc = libsbml.readSBMLFromString(xml)
    model = doc.getModel()
    erk = read_json(ROOT / AUDIT)['source_erk_species']
    phospho = {k for k, record in erk.items() if record['activation_phosphate_ledger_weight'] == 2}
    groups = dict(ERK=phospho, AKT_T308=DUAL | LOOP_ONLY, AKT_T308_including_ambiguous=DUAL | LOOP_ONLY | AMBIGUOUS,
                  AKT_S473=DUAL)
    weights = {}
    for name, group in groups.items():
        weights[name] = np.zeros(len(rhs.species))
        for species in group:
            compartment = model.getSpecies(species).getCompartment()
            weights[name][rhs.species.index(species)] = model.getCompartment(compartment).getSize()
    initial = rhs.initial_state.copy()
    ratios = receptor_ratios(args.expression).get(args.stock, dict.fromkeys(RECEPTORS, 1.))
    for receptor, ratio in ratios.items():
        for species in (receptor, 'm_' + RECEPTORS[receptor]):
            initial[rhs.species.index(species)] *= ratio
    tolerance = 1e-8
    prepared = solve(rhs, initial, [0, 16 * 60], tolerance).y[:, -1]
    if args.inhibitors:
        from forecast_benary_single_cell import kinase_targets
        from simulate_egfr_kinase_block import audited_constants
        minute_grid = list(range(91))
        interventions = {'U0126': (dict(kinase_targets(model)['MEK'].values()), .25),
                         'AG1478': (audited_constants(model)[0], .1)}
        conditions = {}
        for inhibitor, (rates, nominal) in interventions.items():
            conditions[inhibitor] = {}
            for retention in (1., nominal, .01, .5):
                for key, value in rates.items():
                    rhs.roadrunner[key] = value * retention
                pretreatment = solve(rhs, prepared, [0, 20], tolerance).y[:, -1]
                control = trajectory(rhs, pretreatment, 'H', 0., minute_grid, tolerance)
                stimulated = trajectory(rhs, pretreatment, 'H', 10., minute_grid, tolerance)
                indices = [i for i, name in enumerate(rhs.species) if name.startswith('m_')
                           and min(control[i].min(), stimulated[i].min()) > 1e-12]
                concentrations = np.log2(stimulated[indices] / control[indices])
                conditions[inhibitor][str(retention)] = {
                    'erk_delta': (weights['ERK'] @ (stimulated - control)).tolist(),
                    'rna': {rhs.species[i][2:]: v[[5, 10, 15, 30, 45, 60, 90]].tolist()
                            for i, v in zip(indices, concentrations)}}
            for key, value in rates.items():
                rhs.roadrunner[key] = value
        args.output.write_text(json.dumps(dict(stock=args.stock, conditions=conditions, pretreatment_minutes=20,
                                               minutes=minute_grid, sbml_sha256=hashlib.sha256(xml.encode()).hexdigest()),
                                          sort_keys=True, allow_nan=False))
        return
    if args.rna:
        minutes = [0, 5, 10, 15, 30, 45, 60, 90]
        vehicle = trajectory(rhs, prepared, 'E', 0., minutes, tolerance)
        indices = [i for i, name in enumerate(rhs.species) if name.startswith('m_') and np.min(vehicle[i]) > 1e-12]
        rna, activity = {}, {}
        dense_minutes = list(range(91))
        vehicle_erk = weights['ERK'] @ trajectory(rhs, prepared, 'E', 0., dense_minutes, tolerance)
        for dose in (.1, .5, 1., 10.):
            rna[str(dose)], activity[str(dose)] = {}, {}
            for ligand in ('E', 'H'):
                states = trajectory(rhs, prepared, ligand, dose, dense_minutes, tolerance)
                activity[str(dose)][ligand] = (weights['ERK'] @ states - vehicle_erk).tolist()
                concentrations = states[indices][:, minutes]
                if np.any(concentrations <= 0):
                    raise ValueError('RNA projection has a nonpositive concentration')
                fold = np.log2(concentrations / vehicle[indices])
                rna[str(dose)][ligand] = {rhs.species[i][2:]: v.tolist() for i, v in zip(indices, fold)}
        args.output.write_text(json.dumps(dict(stock=args.stock, receptor_ratios=ratios, minutes=minutes,
                                               rna=rna, erk_delta=activity, erk_minutes=dense_minutes, sbml_sha256=hashlib.sha256(xml.encode()).hexdigest()),
                                          sort_keys=True, allow_nan=False))
        return
    doses = {}
    for dose in (5, 10):
        doses[str(dose)] = {}
        for ligand in ('E', 'H'):
            states = trajectory(rhs, prepared, ligand, dose, MINUTES, tolerance)
            doses[str(dose)][ligand] = {name: (weight @ states).tolist() for name, weight in weights.items()}
    record = dict(stock=args.stock, receptor_ratios=ratios, minutes=MINUTES, doses=doses, species=len(rhs.species),
                  withdrawal_hours=16, tolerance=tolerance, sbml_sha256=hashlib.sha256(xml.encode()).hexdigest())
    args.output.write_text(json.dumps(record, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
