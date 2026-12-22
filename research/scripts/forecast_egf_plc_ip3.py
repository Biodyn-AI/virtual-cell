"""Freeze selective withdrawal of EGF-liganded PLC catalysis across lipid, protein and RNA assays."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from fit_hgf_signal_availability import trajectory
from forecast_accornero_akt import AMBIGUOUS, DUAL
from forecast_bulk_dag_transfer import scenario_path
from forecast_egf_dag_lipid import DAG, verify_moiety
from predict_erk_gse282654 import AUDIT
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN = ROOT / 'docs/EGF_PLC_IP3_AND_SIGNAL_PLAN.md'
FRACTIONS = {'native': 1., 'ten_percent': .1, 'withdrawn': 0.}
COHORTS = {18: ([0, 60, 240, 480, 1440, 2880], [10]), 20: ([0, 5], [10, 20, 50, 100]),
           23: ([0, .5, 1, 15], [10]), 28: ([0, .5, 1, 15], [10])}
SOURCES = {'IP  measurements.xlsx': '15a159c8d8a1f68d7c546c86adeb56e82badea3d967a0904239e4ac3ef973619',
           '10-05-2013 - LiCl.xlsx': '2760b021564c811909782a7a62a413d13cc271b369aaba45153dce68aff260a0',
           'EGF1 10ng-ml.xlsx': 'b1cad4a37d82e944de81eac3272aec2adf0ac1e84aabfd40b465aa8968cf0131',
           'EGF4  100ng-ml.xlsx': 'bb9d35eca6988aa22f08d84affb11e96059eb9b234dba6143ec559f75842df93',
           'integrin2021-fig5.jpg': '043393300175c44661d16e1c4daf062acd65d511e41aee3777245ccd00279dfb',
           'integrin2021-supp.pdf': 'ecac0410ebcf932aa45c477de127c7fabaca73d9e314bb5e08d7f2de6c7db478'}
SEAL = RESULTS / 'egf_plc_ip3_forecast_seal.json'


def is_egf_bound(substrate):
    return substrate.startswith('pEE1') and substrate.endswith('_PLCg_PIP2')


def forecast(label):
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    parent = sha256(xml.encode()).hexdigest()
    require(parent == read_json(scenario_path(18))['model_sha256'], 'Different model background')
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    verify_moiety(model)
    changed = {}
    for j in range(1, 30):
        reaction = model.getReaction(f'vRP27_{j}')
        substrate = reaction.getReactant(0).getSpecies()
        require({p.getSpecies(): p.getStoichiometry() for p in reaction.getListOfProducts()} ==
                {substrate.removesuffix('_PIP2'): 1., 'DAG': 1., 'IP3': 1.}, 'Different PLC product ledger')
        if is_egf_bound(substrate):
            parameter = f'k{1419+j}'
            require(model.getParameter(parameter).getValue() == 1. and
                    libsbml.formulaToL3String(reaction.getKineticLaw().getMath()) ==
                    f'{parameter} * {substrate} * Cytoplasm', 'Different EGF-liganded PLC reaction')
            changed[reaction.getId()] = dict(substrate=substrate, parameter=parameter, residual=FRACTIONS[label])
            model.getParameter(parameter).setValue(FRACTIONS[label])
    require(set(changed) == {f'vRP27_{j}' for j in range(1, 9)}, 'Ligand recognition changed')
    altered = xml if label == 'native' else libsbml.writeSBMLToString(document)
    rhs = ConcentrationRHS(altered, {s: 0. for s in LIGANDS})
    erk = read_json(ROOT / AUDIT)['source_erk_species']
    groups = {'ppERK': {s for s, meta in erk.items() if meta['activation_phosphate_ledger_weight'] == 2},
              'S473_known': DUAL, 'S473_upper': DUAL | AMBIGUOUS, 'IP3': {'IP3'}, 'total_DAG': DAG}
    weights = {}
    for name, species in groups.items():
        weights[name] = ([rhs.species.index(s) for s in sorted(species)],
                         np.array([model.getCompartment(model.getSpecies(s).getCompartment()).getSize() for s in sorted(species)]))
    genes = [*read_json(RESULTS / 'flat90_gupta_stock_freeze.json')['target_ids'], 'MYC', 'DUSP6']
    gene_indices = [rhs.species.index('m_' + g) for g in genes]
    runs = {}
    for hours, (minutes, doses) in COHORTS.items():
        prepared = solve(rhs, rhs.initial_state, [0, hours * 60], 1e-9).y[:, -1]
        arms = {}
        vehicle = trajectory(rhs, prepared, 'E', 0., minutes, 1e-9)
        for dose in (0, *doses):
            state = trajectory(rhs, prepared, 'E', dose * .156, minutes, 1e-9) if dose else vehicle
            arm = {name: (w @ state[indices]).tolist() for name, (indices, w) in weights.items()}
            require(all(min(v) > 0 for v in arm.values()), 'Nonpositive molecular observer')
            if hours == 18:
                arm['rna_log2_vs_vehicle'] = dict(zip(genes, np.log2(state[gene_indices] / vehicle[gene_indices]).tolist()))
            arms[str(dose)] = arm
        runs[str(hours)] = dict(minutes=minutes, by_EGF_ng_ml=arms)
    return dict(parent_sha256=parent, sbml_sha256=sha256(altered.encode()).hexdigest(), units='nmol per cell',
                residual=FRACTIONS[label], reactions=changed, cohorts=runs, plan_sha256=sha(PLAN), code_sha256=sha(Path(__file__)))


def forecast_path(label):
    return RESULTS / f'egf_plc_ip3_{label}_forecast.json.gz'


def registration(directory):
    for name, digest in SOURCES.items():
        require(sha(directory / name) == digest, 'Different source file ' + name)
    for label, f in FRACTIONS.items():
        r = read_json(forecast_path(label))
        require(r['residual'] == f and r['code_sha256'] == sha(Path(__file__)) and r['plan_sha256'] == sha(PLAN),
                'Unregistered activity or code identity')
    return dict(forecasts={k: sha(forecast_path(k)) for k in FRACTIONS}, sources=SOURCES, plan_sha256=sha(PLAN),
                code_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*FRACTIONS, 'seal'))
    parser.add_argument('--sources', type=Path)
    options = parser.parse_args()
    target = SEAL if options.mode == 'seal' else forecast_path(options.mode)
    save(target, registration(options.sources) if options.mode == 'seal' else forecast(options.mode))
    print(sha(target))
