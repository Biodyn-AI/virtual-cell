#!/usr/bin/env python3
"""Read-only DUSP6 RNA and total-MKP3 turnover audit of retained trajectories."""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
import sys

import libsbml
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_pten_pool import birth_convolution_bounds, digest, unit_factor

POOL = ('MKP3', 'pERK_MKP3', 'ppERK_MKP3')
EXPECTED_NET = {'vTL92': 1., 'vTLCd78': -1., 'vPd76': -1., 'vPd77': -1.,
                'vP64': 0., 'vP65': 0., 'vP66': 0., 'vP68': 0., 'vP69': 0.}
LAWS = {
    'vTL92': 'k94_1 * m_DUSP6 * (EIF4E / (k94_2 + EIF4E)) * Cytoplasm',
    'vTLCd78': 'k221 * MKP3 * Nucleus',
    'vPd76': 'k2425 * pERK_MKP3 * Cytoplasm',
    'vPd77': 'k2426 * ppERK_MKP3 * Cytoplasm',
    'vTCd92': 'k2953 * m_DUSP6 * Cytoplasm',
}


def audit_source(sbml):
    """Prove the complete amount balance, retaining the nuclear-volume factor.

    Binding redistributes one MKP3 moiety. All three forms are cytoplasmic,
    but the free-protein loss law multiplies by Nucleus. Thus its effective
    amount loss constant is k221*Vn/Vc, rather than the printed k221 alone.
    No biological correction or common-loss approximation is applied.
    """
    document = libsbml.readSBMLFromString(sbml); model = document.getModel()
    if (model is None or any(document.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
                            for i in range(document.getNumErrors()))):
        raise ValueError('Unreadable SBML')
    if (model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments()
            or model.getNumFunctionDefinitions() or model.isSetConversionFactor()
            or any(s.isSetConversionFactor() for s in model.getListOfSpecies())):
        raise ValueError('Hidden state updates or conversion factors invalidate this proof')
    if {s.getId() for s in model.getListOfSpecies() if 'MKP3' in s.getId()} != set(POOL):
        raise ValueError('The explicitly reviewed MKP3 moiety pool changed')
    if unit_factor(model, model.getTimeUnits(), 'second') != 1:
        raise ValueError('Reviewed source seconds required')
    volumes = {}
    for name in ['Cytoplasm', 'Nucleus']:
        compartment = model.getCompartment(name)
        if (compartment is None or not compartment.getConstant()
                or not np.isfinite(compartment.getSize()) or compartment.getSize() <= 0
                or unit_factor(model, compartment.getUnits() or model.getVolumeUnits(), 'litre') != 1):
            raise ValueError('Positive constant litre compartments required')
        volumes[name] = compartment.getSize()
    initial = {}
    for name in [*POOL, 'm_DUSP6']:
        species = model.getSpecies(name)
        if (species is None or species.getCompartment() != 'Cytoplasm'
                or species.getConstant() or species.getBoundaryCondition()
                or species.getHasOnlySubstanceUnits() or not species.isSetInitialConcentration()
                or not np.isfinite(species.getInitialConcentration()) or species.getInitialConcentration() < 0
                or unit_factor(model, species.getSubstanceUnits() or model.getSubstanceUnits(), 'mole') != 1e-9):
            raise ValueError('Dynamic cytoplasmic nM pool coordinates required')
        initial[name] = species.getInitialConcentration()
    protein_net, rna_net = {}, {}
    for reaction in model.getListOfReactions():
        pool_found = rna_found = False; pool_delta = rna_delta = 0.
        for sign, references in [(-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())]:
            for ref in references:
                if ref.getSpecies() in (*POOL, 'm_DUSP6'):
                    if not ref.getConstant() or ref.isSetStoichiometryMath():
                        raise ValueError('Dynamic stoichiometry is unsupported')
                if ref.getSpecies() in POOL:
                    pool_found = True; pool_delta += sign*ref.getStoichiometry()
                if ref.getSpecies() == 'm_DUSP6':
                    rna_found = True; rna_delta += sign*ref.getStoichiometry()
        if pool_found: protein_net[reaction.getId()] = pool_delta
        if rna_found: rna_net[reaction.getId()] = rna_delta
    if protein_net != EXPECTED_NET or rna_net != {'vTC92': 1., 'vTCd92': -1.}:
        raise ValueError('RNA/protein birth, death or internal redistribution changed')
    for name, formula in LAWS.items():
        reaction = model.getReaction(name); law = reaction.getKineticLaw()
        if (reaction.getReversible() or law is None
                or libsbml.formulaToL3String(law.getMath()) != formula
                or law.getNumLocalParameters() or law.getNumParameters()):
            raise ValueError('Reviewed unshadowed irreversible kinetic law required: '+name)
    values = {}
    for name in ['k221', 'k2425', 'k2426', 'k2953']:
        parameter = model.getParameter(name)
        if (parameter is None or not parameter.getConstant()
                or not np.isfinite(parameter.getValue()) or parameter.getValue() < 0):
            raise ValueError('Finite nonnegative constant loss rates required')
        values[name] = parameter.getValue()
    effective = [values['k221']*volumes['Nucleus']/volumes['Cytoplasm'],
                 values['k2425'], values['k2426']]
    # Bound the exact ratio of binary source constants rather than assuming
    # one ULP covers a sequence of rounded multiplication/division operations.
    exact = [Fraction.from_float(values['k221'])*Fraction.from_float(volumes['Nucleus'])
             / Fraction.from_float(volumes['Cytoplasm']),
             Fraction.from_float(values['k2425']), Fraction.from_float(values['k2426'])]
    low, high = float(min(exact)), float(max(exact))
    if Fraction.from_float(low) > min(exact): low = float(np.nextafter(low, -np.inf))
    if Fraction.from_float(high) < max(exact): high = float(np.nextafter(high, np.inf))
    return {'protein_pool_species': list(POOL), 'protein_pool_stoichiometry': protein_net,
            'rna_stoichiometry': rna_net, 'reviewed_laws': LAWS,
            'protein_effective_decay_s_inverse': effective, 'rna_decay_s_inverse': values['k2953'],
            'protein_decay_comparison_interval_s_inverse': [low, high],
            'cytoplasm_litre': volumes['Cytoplasm'], 'nucleus_litre': volumes['Nucleus'],
            'initial_protein_pool_nM': sum(initial[name] for name in POOL),
            'initial_rna_nM': initial['m_DUSP6'], 'free_decay_uses_nuclear_volume': True,
            'scope': 'Exact native numerical amount convention; no new physiological turnover measurement.'}


def check_pool(times, cumulative, observed, decay_interval):
    """Bound turnover with kmin*B <= total loss <= kmax*B.

    The positive birth measure is known only through retained increments.
    Fastest/slowest loss comparison solutions and within-step extremal birth
    timing give bounds without interpolating rates or unknown pool fractions.
    """
    rates = np.asarray(decay_interval, float); observed = np.asarray(observed, float)
    if (rates.shape != (2,) or not np.all(np.isfinite(rates))
            or not 0 <= rates[0] <= rates[1]
            or observed.shape != np.asarray(times).shape or not np.all(np.isfinite(observed))
            or np.any(observed < 0)):
        raise ValueError('Ordered nonnegative finite decay interval and pool required')
    low, _ = birth_convolution_bounds(times, cumulative, observed[0], rates[1])
    _, high = birth_convolution_bounds(times, cumulative, observed[0], rates[0])
    scale = 1e-26 + 1e-6*np.maximum.reduce([
        np.full_like(observed, observed[0]), observed, np.asarray(cumulative)])
    violation = np.maximum.reduce([low-observed, observed-high, np.zeros_like(observed)])
    death = float(np.asarray(cumulative)[-1] - (observed[-1]-observed[0]))
    return {'passed': bool(np.all(violation <= scale) and death >= -scale[-1]),
            'maximum_normalized_violation': float(np.max(violation/scale)),
            'maximum_bound_width_mol': float(np.max(high-low)),
            'initial_pool_mol': float(observed[0]), 'final_pool_mol': float(observed[-1]),
            'net_pool_change_mol': float(observed[-1]-observed[0]),
            'gross_birth_mol': float(np.asarray(cumulative)[-1]),
            'inferred_gross_death_mol': death, 'decay_interval_s_inverse': rates.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]; run = args.run.resolve()
    summary_path = run/'summary.json'; manifest_path = run/'manifest.json'
    summary = json.loads(summary_path.read_text())
    if summary.get('passed') is not True or not summary.get('source_reference_code_candidate_unchanged'):
        raise ValueError('An accepted unchanged-source expression run is required')
    native = root/summary['protocol']['native_model_path']
    candidate = run/'SPARCED_DUSP6_induced_component_off.xml'
    if digest(native) != 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c':
        raise ValueError('Reviewed native source changed')
    if digest(candidate) != summary['candidate_proof']['candidate_sha256']:
        raise ValueError('Retained candidate changed')
    if digest(manifest_path) != summary['artifact_sha256']['manifest.json']:
        raise ValueError('Expression manifest changed')
    source = audit_source(native.read_text())
    if audit_source(candidate.read_text()) != source:
        raise ValueError('Control changed a pool identity or loss mechanism')
    snapshots = {str(path): digest(path) for path in [native, candidate, summary_path,
        manifest_path, Path(__file__), Path(__file__).with_name('audit_pten_pool.py')]}
    expected_events = {'PTEN_RNA': ('vTC102','m_PTEN'), 'PTEN_protein': ('vTL102','PTEN'),
        'DUSP6_RNA': ('vTC92','m_DUSP6'), 'DUSP6_protein': ('vTL92','MKP3')}
    times_expected = np.linspace(0, summary['protocol']['duration_seconds'], summary['protocol']['recorded_times'])
    interval = source['protein_decay_comparison_interval_s_inverse']
    checks = {}
    for condition in summary['protocol']['conditions']:
        name = condition['name']
        if name not in summary['conditions'] or name in checks or Path(name).name != name:
            raise ValueError('Unique accepted condition names required')
        path = run/(name+'.npz'); snapshots[str(path)] = digest(path)
        if snapshots[str(path)] != summary['artifact_sha256'][path.name]:
            raise ValueError('Accepted expression trace changed')
        with np.load(path, allow_pickle=False) as trace:
            times, states, births = trace['times'], trace['concentrations'], trace['cumulative_birth_mol']
            species, events = trace['species'].tolist(), trace['event_names'].tolist()
            owners = dict(zip(events, zip(trace['event_reactions'].tolist(), trace['event_products'].tolist())))
            if (owners != expected_events or len(events) != 4 or len(set(species)) != len(species)
                    or not np.array_equal(times, times_expected) or states.shape != (len(times), len(species))
                    or births.shape != (len(times), 4) or not np.all(np.isfinite(states))):
                raise ValueError('Retained event, state or time contract differs')
            factor = source['cytoplasm_litre']*1e-9
            protein_forms = states[:,[species.index(key) for key in POOL]]
            if np.any(protein_forms < 0):
                raise ValueError('Decay comparison requires every protein form nonnegative; no clipping')
            protein = protein_forms.sum(axis=1)*factor
            rna = states[:,species.index('m_DUSP6')]*factor
            if (not np.isclose(protein[0], source['initial_protein_pool_nM']*factor, rtol=1e-14, atol=0)
                    or not np.isclose(rna[0], source['initial_rna_nM']*factor, rtol=1e-14, atol=0)):
                raise ValueError('Initial source pools changed')
            checks[name] = {
                'protein': check_pool(times,births[:,events.index('DUSP6_protein')],protein,interval),
                'RNA': check_pool(times,births[:,events.index('DUSP6_RNA')],rna,
                                  [source['rna_decay_s_inverse']]*2)}
    if not all(item['passed'] for pair in checks.values() for item in pair.values()):
        raise ValueError('Native source pool balance failed its comparison bounds')
    if any(digest(path) != sha for path, sha in snapshots.items()):
        raise ValueError('An audit input changed')
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
              'source': source, 'conditions': checks, 'input_and_code_sha256': snapshots,
              'new_integrations': 0, 'new_optimizations': 0, 'experimental_validation': False,
              'scope': 'Read-only native turnover/ownership check; no full dual-phosphatase or new kinetics claim.'}
    with args.output.open('x') as handle: handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'conditions':len(checks),'output':str(args.output)}))


if __name__ == '__main__': main()
