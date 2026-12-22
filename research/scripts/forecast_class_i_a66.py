"""Forecast A66-sensitive class I catalysis in the intact human signaling and expression model."""
import argparse
import csv
from hashlib import sha256
from math import isfinite
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from fit_hgf_signal_availability import preparation, trajectory
from forecast_accornero_akt import DUAL, source_ledger
from forecast_benary_single_cell import kinase_targets
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from vhcell.rna_regulation_profiles import build_research_profile

CLOCKS = [0, .25, .5, 1, 2, 5, 10, 15, 40, 90, 180, 300]
PLAN = ROOT / 'docs/PI3K_CLASS_I_RNA_TRANSFER_PLAN.md'
GENE_IDS = RESULTS / 'flat90_gupta_stock_freeze.json'
LIPIDS = {'PIP3', 'PIP3_AKT', 'PIP3_PDK1', 'PIP3_pAKT', 'PIP3_ppAKT', 'PIP3_PTEN',
          'PIP3_AKT_PIP3_PDK1', 'PIP3_pAKT_mTORC2'}


def class_i_targets(annotations):
    # The upstream audit checks the exact substrate, products and catalytic rate law.
    selected = {name: pair for name, pair in annotations.items() if name.startswith('vRP30_')}
    require(set(selected) == {f'vRP30_{i}' for i in range(1, 30)}, 'Changed receptor class I reactions')
    return selected


def lipid_multiplicities(species):
    weights = {name: name.split('_').count('PIP3') for name in species if 'PIP3' in name.split('_')}
    require(set(weights) == LIPIDS and sum(weights.values()) == 9, 'PIP3 stock composition changed')
    return weights


def stimulus_excess_ratio(vehicle_egf, vehicle_mock, inhibitor_egf, inhibitor_mock):
    require(all(isfinite(x) for x in (vehicle_egf, vehicle_mock, inhibitor_egf, inhibitor_mock))
            and vehicle_egf > vehicle_mock, 'No positive vehicle EGF excess')
    return (inhibitor_egf - inhibitor_mock) / (vehicle_egf - vehicle_mock)


def build_context(tol):
    rhs, starved, erk, signature = preparation(tol, 18)
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    require(sha256(xml.encode()).hexdigest() == signature, 'Starvation used a different cell')
    doc = libsbml.readSBMLFromString(xml)
    model = doc.getModel()
    ledger, _ = source_ledger(model)
    parameters = class_i_targets(kinase_targets(model)['PI3K'])
    species_path = ROOT / 'data/sparced/input_files/Species.txt'
    with species_path.open() as source:
        rows = {r['species']: r for r in csv.DictReader(source, delimiter='\t')}
    catalytic_subunits = set(rows['PI3K1']['Annotation_HGNC'].split())
    require({'PIK3CA','PIK3CB','PIK3CD','PIK3CG'} <= catalytic_subunits
            and rows['PI3K2']['Annotation_HGNC'].split() == ['PIK3C2A'], 'Source lipid kinase identity changed')
    lipid = lipid_multiplicities(rhs.species)
    volume = model.getCompartment('Cytoplasm').getSize()
    def amounts(composition):
        vec = np.zeros(len(rhs.species))
        for name, stoich in composition.items():
            compartment = model.getSpecies(name).getCompartment()
            vec[rhs.species.index(name)] = stoich * model.getCompartment(compartment).getSize()
        return vec
    shapes = {'PIP3_total_nmol': amounts(lipid), 'ppAKT_nmol': amounts(dict.fromkeys(DUAL, 1)),
              'AKT_total_nmol': amounts(dict.fromkeys(ledger, 1)), 'ppERK_nmol': erk}
    require(all(model.getSpecies(s).getCompartment() == 'Cytoplasm' for s in lipid) and volume > 0,
            'Whole-cell lipid representation changed')
    genes = [*read_json(GENE_IDS)['target_ids'], 'MYC', 'DUSP6']
    indices = {g: rhs.species.index('m_' + g) for g in genes}
    indices['PIP3_free_nM'] = rhs.species.index('PIP3')
    return rhs, starved, parameters, indices, shapes, signature


def forecast(context, fraction, tol, clocks=CLOCKS):
    require(isfinite(fraction) and 0 <= fraction <= 1, 'Residual class I activity must be in [0,1]')
    rhs, starved, parameters, indices, shapes, _ = context
    # Reset every targeted rate from its XML value before a new arm or root-finder iteration.
    for rate, value in parameters.values():
        rhs.roadrunner[rate] = fraction * value
    prepared = solve(rhs, starved.copy(), [0,20], tol).y[:, -1]
    arms = {}
    for arm, dose in [('mock', 0.), ('EGF', 1.56)]:
        states = trajectory(rhs, prepared, 'E', dose, clocks, tol)
        values = {name: states[i].tolist() for name, i in indices.items()}
        values.update({name: (vector @ states).tolist() for name, vector in shapes.items()})
        require(all(np.isfinite(row).all() and min(row) >= 0 for row in values.values()),
                'Negative or nonfinite monitored stock')
        arms[arm] = values
    return arms


def write_forecast(fractions, tol, output):
    context = build_context(tol)
    arms = {str(float(x)): forecast(context, x, tol) for x in fractions}
    save(output, dict(minutes=CLOCKS, pretreatment_minutes=20, withdrawal_hours=18, EGF_nM=1.56,
                      tolerance=tol, residuals=arms, kinase_parameters=context[2], sbml_sha256=context[5],
                      registered_genes=read_json(GENE_IDS)['target_ids'], extra_RNAs=['MYC','DUSP6'],
                      source_sha256={p.name: sha(p) for p in (PLAN, GENE_IDS, Path(__file__))}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fractions', type=float, nargs='+', default=[0., .1, .5, 1.])
    cli.add_argument('--grade', choices=('standard','tight'), default='tight')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    write_forecast(args.fractions, 1e-9 if args.grade == 'tight' else 1e-7, args.output)
