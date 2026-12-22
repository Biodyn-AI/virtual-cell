"""Run lipid-calibrated A66 or alpelisib treatment with RNA and nine finite translation costs."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path

from score_flat90_transfer import RESULTS, read_json, require, save, sha

DONORS = {
    'A66': ('class_i_pi3k_a66_lipid_fit.json.gz', '5a95784e30e9fe7bb23ab26902da5e2cdd50cbe5a25317c8b2b72e6392bca762', 2.),
    'alpelisib': ('alpelisib_class_i_lipid_fit.json.gz', '0615aa1698e5e07d4eb61d22cc6cadc2cbcf5ae31f16d22467f45380e0cb32c1', 1.),
}


def enrolled_drugs(drugs):
    require(drugs and len(set(drugs)) == len(drugs) and set(drugs) <= DONORS.keys(),
            'Select unique, lipid-calibrated drug exposures')
    arms = {'vehicle': dict(fraction=1., micromolar=0.)}
    for drug in drugs:
        filename, expected, dose = DONORS[drug]
        path = RESULTS / filename
        require(sha(path) == expected, 'Different lipid fit for ' + drug)
        fit = read_json(path)
        arms[drug] = dict(fraction=fit['fraction'], micromolar=dose, source_sha256=expected,
                          parent_sha256=fit['sbml_sha256'] if drug == 'A66' else fit['parent_sha256'])
    return arms


def validate_sampling(minutes, *, maximum_minutes=1440):
    require(len(minutes) >= 2 and minutes[0] == 0 and minutes[-1] <= maximum_minutes and all(map(isfinite, minutes))
            and all(a < b for a, b in zip(minutes, minutes[1:])), f'Use increasing minutes from zero through {maximum_minutes}')


def simulate(drugs, minutes, grade, isoform_library=None):
    import libsbml
    import numpy as np
    from fit_erk_rna_response import background, solve
    from forecast_benary_single_cell import kinase_targets
    from forecast_class_i_a66 import GENE_IDS, class_i_targets, lipid_multiplicities
    from simulate_egfr_kinase_block import protein_weights
    from simulate_mcf10a_gefitinib import finite, funded, restart_ledger
    from simulate_mcf10a_kinase_response import observed_chain_costs
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    validate_sampling(minutes)
    doses = enrolled_drugs(drugs)
    base = background()
    xml, _ = build_research_profile(base, 'flat90-pol2', RESULTS)
    signature = sha256(xml.encode()).hexdigest()
    require(all(doses[d]['parent_sha256'] == signature for d in drugs), 'Incompatible model and drug calibration')
    ledger, ledger_sha = finite.load_reference_ledger()
    laws, refs, lengths, initial = finite.funding_inputs(xml, ledger, reference_sbml=base, expanded=True)
    costs, evidence = observed_chain_costs(isoform_library, refs) if isoform_library else (None, None)
    rhs = ConcentrationRHS(xml, {s: 0. for s in LIGANDS})
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    rates = class_i_targets(kinase_targets(model)['PI3K'])
    weights, _ = protein_weights(model, rhs.species)
    lipid = lipid_multiplicities(rhs.species)
    volume = model.getCompartment('Cytoplasm').getSize()
    genes = [*read_json(GENE_IDS)['target_ids'], 'MYC', 'DUSP6']
    ids = [rhs.species.index('m_' + gene) for gene in genes]
    tol = {'standard': 1e-8, 'tight': 1e-9}[grade]

    def stage(start, finite_start, times):
        signal = solve(rhs, start, times, tol, dense=True)
        stocks, audit = funded(signal, rhs.species, laws, lengths, finite_start, grade, times, chain_costs=costs)
        require(np.isfinite(stocks).all() and stocks.min() >= 0., 'Invalid finite stock or translation flux')
        return signal, stocks, audit

    withdrawal, initial_stocks, initial_audit = stage(rhs.initial_state, initial[grade], [0, 1080])
    arms = {}
    for label, exposure in doses.items():
        for parameter, native in rates.values():
            rhs.roadrunner[parameter] = native * exposure['fraction']
        # Propagate all nutrient stocks through both experimental changes. Each new time origin has fresh flux meters.
        pre, pre_stocks, pre_audit = stage(withdrawal.y[:, -1], restart_ledger(initial_stocks[:, -1]), [0, 20])
        arms[label] = dict(pretreatment_states=pre_stocks.T.tolist(), pretreatment_audit=pre_audit, stimulus={})
        for condition, dose in [('mock', 0.), ('EGF', 1.56)]:
            start = add_ligand_bolus(rhs.species, pre.y[:, -1], 'E', dose) if dose else pre.y[:, -1]
            signal, stocks, audit = stage(start, restart_ledger(pre_stocks[:, -1]), minutes)
            rna = signal.y[ids]
            require(rna.min() > 0., 'Nonpositive RNA amount')
            pip3 = sum(n * signal.y[rhs.species.index(s)] * volume for s, n in lipid.items())
            arms[label]['stimulus'][condition] = dict(rna_nM=dict(zip(genes, rna.tolist())),
                protein_nmol={g: (w @ signal.y).tolist() for g, w in weights.items()}, PIP3_nmol=pip3.tolist(),
                states=stocks.T.tolist(), audit=audit)
    return dict(grade=grade, withdrawal_minutes=1080, pretreatment_minutes=20, EGF_bolus_nM=1.56,
                minutes=list(minutes), exposures=doses, sbml_sha256=signature, ledger_sha256=ledger_sha,
                chain_costs=costs or {g: refs[g]['per_chain'] for g in lengths}, isoform_evidence=evidence,
                state_names=[*finite.NAMES[:28], *[g + '_meter' for g in lengths]], units=['M'] * 28 + ['mol'] * 9,
                withdrawal_endpoint=initial_stocks[:, -1].tolist(), withdrawal_audit=initial_audit, arms=arms,
                source_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--drug', choices=list(DONORS), nargs='+', required=True)
    cli.add_argument('--minutes', type=float, nargs='+', default=[0., 1., 15., 40., 90., 180., 300.])
    cli.add_argument('--grade', choices=['standard', 'tight'], default='standard')
    cli.add_argument('--isoform-library', type=int, choices=[1, 2])
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    save(args.output, simulate(args.drug, args.minutes, args.grade, args.isoform_library))
