"""Measure one-way DUSP6, FOS and MYC translation demand in matched EGF/vehicle arms."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import libsbml
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.fos_refractory import FosRefractory, build_fos_sbml
from vhcell.ieg_translation_demand import chain_cost, integrate_births, mixture_contrast_bounds
from vhcell.myc_transcription import apply_myc_gain_sbml
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, BoundedSparseJacobian

TIMES = 60.*np.array([0., 15., 40., 90., 180., 300.])
REACTIONS = {"DUSP6": ("vTL92", "k94", "MKP3"), "FOS": ("vTL98", "k100", "cFos"),
             "MYC": ("vTL100", "k102", "cMyc")}
REFERENCE_IDS = {"DUSP6": ["Q16828"], "FOS": ["P01100-1", "P01100-2", "P01100-3"],
                 "MYC": ["P01106-2", "P01106-1", "P01106-3"]}


def audit_laws(source, reactions=REACTIONS):
    model = libsbml.readSBMLFromString(source).getModel()
    unit = model.getUnitDefinition(model.getSubstanceUnits()).getUnit(0)
    if ((model.getTimeUnits(), model.getVolumeUnits(), model.getSubstanceUnits()) != ('second', 'litre', 'substance')
            or model.getUnitDefinition('substance').getNumUnits() != 1
            or (libsbml.UnitKind_toString(unit.getKind()), unit.getScale(), unit.getMultiplier(), unit.getExponent())
            != ('mole', -9, 1., 1.)):
        raise ValueError('Expected source seconds, litres and nanomoles')
    laws = {}
    for gene, (identifier, prefix, product) in reactions.items():
        reaction = model.getReaction(identifier)
        formula = libsbml.formulaToL3String(reaction.getKineticLaw().getMath())
        rna = 'm_' + gene
        if (formula != f"{prefix}_1 * {rna} * (EIF4E / ({prefix}_2 + EIF4E)) * Cytoplasm"
                or reaction.getNumReactants() or reaction.getNumProducts() != 1 or reaction.getReversible()
                or reaction.getProduct(0).getSpecies() != product or reaction.getProduct(0).getStoichiometry() != 1
                or {m.getSpecies() for m in reaction.getListOfModifiers()} != {rna, 'EIF4E'}):
            raise ValueError(f"Translation reaction changed for {gene}")
        laws[gene] = {"reaction": identifier, "law": formula, "mRNA": rna, "product": product,
                      "product_compartment": model.getSpecies(product).getCompartment(),
                      "source_volume_L": model.getCompartment('Cytoplasm').getSize(),
                      "kappa": model.getParameter(prefix+'_1').getValue(), "Km": model.getParameter(prefix+'_2').getValue()}
    return laws


def references():
    path = ROOT / 'results/mane_sequence_audit.json'
    mane = json.loads(path.read_bytes())
    refs = {}
    for gene, ids in REFERENCE_IDS.items():
        exact = next(row['protein'] for row in mane['paired_RefSeq_Ensembl_comparisons'] if row['symbol'] == gene)
        if exact['status'] != 'identical_reference_pair':
            raise ValueError(f'Unverified MANE reference for {gene}')
        refs[gene] = {}
        for accession in ids:
            url = f'https://rest.uniprot.org/uniprotkb/{accession}.fasta'
            with urlopen(url, timeout=30) as response:
                body = response.read(10000)
                release = response.headers['X-UniProt-Release']
            header, *lines = body.decode('ascii').splitlines()
            sequence = ''.join(lines)
            if (not header.startswith(f'>sp|{accession}|') or 'OX=9606' not in header or f'GN={gene} ' not in header+' '
                    or not sequence or not set(sequence) <= set('ACDEFGHIKLMNPQRSTVWY') or len(body) == 10000):
                raise ValueError(f'Unexpected reviewed human sequence for {accession}')
            digest = sha256(sequence.encode()).hexdigest()
            row = dict(accession=accession, release=release, source=url, raw_fasta_sha256=sha256(body).hexdigest(),
                       sequence_sha256=digest, residues=len(sequence), per_chain=chain_cost(len(sequence)))
            if accession == ids[0]:
                if set(exact['sequence_sha256_compared']) != {digest}:
                    raise ValueError(f'MANE and reviewed reference sequence mismatch for {gene}')
                row['identical_MANE_Select_RefSeq_Ensembl'] = exact['accessions']
            refs[gene][accession] = row
    return refs, sha256(path.read_bytes()).hexdigest()


def run_arm(rhs, laws, dose):
    rhs.initial_state[rhs.species.index('E')] = dose
    comparisons = {}
    jacobian = BoundedSparseJacobian(rhs)
    for name, tolerance in [('standard', 1e-7), ('tight', 1e-9)]:
        solution = solve_ivp(rhs, (TIMES[0], TIMES[-1]), rhs.initial_state.copy(), method='BDF',
                             jac=jacobian, dense_output=True, rtol=tolerance, atol=1e-12)
        if not solution.success or solution.t[-1] != TIMES[-1]:
            raise ValueError(f'Incomplete translation trajectory for {dose} nM EGF')
        states = solution.sol(TIMES)
        if not np.all(np.isfinite(states)):
            raise ValueError('Nonfinite native state')
        # Direct reaction queries test the independently projected law and amount
        # scaling; native kinetic parameters lack explicit individual unit tags.
        max_rate_error = 0.
        for col, t in enumerate(TIMES):
            rhs(t, states[:, col])
            for gene, law in laws.items():
                rna = states[rhs.species.index(law['mRNA']), col]
                eif4e = states[rhs.species.index('EIF4E'), col]
                projected = law['kappa']*rna*(eif4e/(law['Km']+eif4e))*law['source_volume_L']*1e-9
                native = float(rhs.roadrunner[law['reaction']])*1e-9
                max_rate_error = max(max_rate_error, abs(native-projected)/native)
        if max_rate_error > 1e-11:
            raise ValueError('Projected translation rate disagrees with live reaction')
        high = integrate_births(solution.sol, rhs.species, laws, TIMES, 8)
        low = integrate_births(solution.sol, rhs.species, laws, TIMES, 4)
        quadrature_error = max(np.max(np.abs(low[g][1:]/high[g][1:] - 1)) for g in laws)
        if quadrature_error > 1e-7 or any(not np.all(np.diff(high[g]) > 0) for g in laws):
            raise ValueError('Unresolved quadrature or invalid gross birth history')
        comparisons[name] = {'accepted_steps': int(len(solution.t)-1), 'max_direct_rate_relative_error': max_rate_error,
                             'quadrature_max_relative_error': float(quadrature_error)}
        if name == 'standard':
            coarse_states, coarse_birth = states, high
    state_error = float(np.max(np.abs(states-coarse_states)/(1e-9+1e-5*np.maximum(abs(states),abs(coarse_states)))))
    birth_error = max(float(np.max(np.abs(coarse_birth[g][1:]/high[g][1:]-1))) for g in laws)
    if state_error > 1 or birth_error > 1e-5:
        raise ValueError(f'Model precision failed: states {state_error}, births {birth_error}')
    return {'gross_chain_birth_mol': {g:v.tolist() for g,v in high.items()},
            'precision': dict(comparisons, full_state_normalized_error=state_error, birth_max_relative_error=birth_error)}


def summarize_models(output):
    # Summed costs use the documented MANE Select sequence for each gene.
    # Report separate contrast bounds when arm-specific isoform mixtures can vary.
    primary = {g: ids[0] for g, ids in REFERENCE_IDS.items()}
    for model in output['models'].values():
        scenarios = model['conditional_reference_costs']
        model['three_gene_MANE_Select_subtotal'] = {
            arm: {unit: np.sum([scenarios[g][accession][arm][unit] for g, accession in primary.items()],
                               axis=0).tolist() for unit in ('ATP_to_AMP_mol', 'GTP_to_GDP_mol')}
            for arm in ('EGF', 'vehicle', 'EGF_minus_vehicle')}
        model['listed_reference_arm_specific_mixture_contrast'] = {
            g: mixture_contrast_bounds(model['arms']['EGF']['gross_chain_birth_mol'][g],
                                       model['arms']['vehicle']['gross_chain_birth_mol'][g],
                                       [r['residues'] for r in refs.values()])
            for g, refs in output['references'].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--myc-only', action='store_true',
                        help='Run the MYC-only signaling revision on the DUSP6 feedback background')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    records, mane_hash = references()
    source = (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').read_text()
    settings = {name: json.loads((ROOT/'results'/filename).read_text()) for name, filename in
                [('DUSP6', 'dusp6_memory_candidate.json'), ('FOS', 'fos_refractory_gse69822_fit.json'),
                 ('MYC', 'myc_transcription_gain_fit.json')]}
    parent = build_feedback_sbml(source, Dusp6Memory(**settings['DUSP6']['parameters']))
    if args.myc_only:
        variants = [('myc_only', apply_myc_gain_sbml(parent, settings['MYC']['gain_fraction']))]
    else:
        combined = apply_myc_gain_sbml(build_fos_sbml(parent, FosRefractory(**settings['FOS']['parameters'])),
                                       settings['MYC']['gain_fraction'])
        variants = [('native', source), ('DUSP6_only', parent), ('combined', combined)]
    laws = audit_laws(source)
    output = dict(minutes=(TIMES/60).tolist(), dose_nM=1.56, translation_reactions=laws,
                  units='mol per source-model cell; source clock in seconds; cytoplasmic volume applied once',
                  scope='Passive complete-chain ledger; ATP charging and GTP elongation only; no finite pool debit',
                  MANE_Select_v1_5_audit_sha256=mane_hash, references=records,
                  unknowns='Native isoforms and MCF10A fractions, internally initiated MYCS products, other isoforms; '
                           'no comprehensive cellular cost bound or full translation machinery costs', models={})
    for label, sbml in variants:
        if audit_laws(sbml) != laws:
            raise ValueError('Transcription edit changed a translation reaction')
        rhs = ConcentrationRHS(sbml, {l:0. for l in LIGANDS})
        arms = {name: run_arm(rhs, laws, dose) for name,dose in [('vehicle', 0.), ('EGF', 1.56)]}
        change = {g: np.subtract(arms['EGF']['gross_chain_birth_mol'][g],
                                 arms['vehicle']['gross_chain_birth_mol'][g]).tolist() for g in laws}
        # Each scenario uses the same declared reference in both arms. A
        # changing isoform mixture would require separate arm-specific weights.
        unit_scenarios = {}
        for gene, references_for_gene in records.items():
            unit_scenarios[gene] = {}
            for accession, reference in references_for_gene.items():
                cost = reference['per_chain']
                unit_scenarios[gene][accession] = {
                    arm: {name+'_mol': (np.array(births)*units).tolist() for name, units in cost.items()}
                    for arm, births in [('vehicle', arms['vehicle']['gross_chain_birth_mol'][gene]),
                                        ('EGF', arms['EGF']['gross_chain_birth_mol'][gene]),
                                        ('EGF_minus_vehicle', change[gene])]}
        output['models'][label] = dict(sbml_sha256=sha256(sbml.encode()).hexdigest(), native_solver_states=len(rhs.species),
                                       arms=arms, EGF_minus_vehicle_chain_mol=change,
                                       conditional_reference_costs=unit_scenarios)
        print(label, {g:v[-1] for g,v in change.items()}, flush=True)
    summarize_models(output)
    with args.out.open('x') as f:
        json.dump(output, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


if __name__ == '__main__':
    main()
