#!/usr/bin/env python3
"""Independently audit retained coupling traces against an exact PTEN pool law.

This is a source/numerical ownership test, not an experimental validation.
No native equations, simulation files, or metabolic fluxes are changed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import libsbml
import numpy as np

NATIVE_SHA256 = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
POOL = ('PTEN', 'PIP3_PTEN')
ABSOLUTE_TOLERANCE_MOL = 1e-26
RELATIVE_TOLERANCE = 1e-6
EXPECTED_STOICHIOMETRY = {'vTL102': 1., 'vTLCd85': -1., 'vPd64': -1.,
                          'vP105': 0., 'vP106': 0., 'vP107': 0.}


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def unit_factor(model, identifier, kind):
    if identifier == kind:
        return 1.
    definition = model.getUnitDefinition(identifier)
    if definition is None or definition.getNumUnits() != 1:
        return None
    unit = definition.getUnit(0)
    if libsbml.UnitKind_toString(unit.getKind()) != kind or unit.getExponent() != 1:
        return None
    return unit.getMultiplier()*10.**unit.getScale()


def audit_source(sbml):
    """Prove B'=J_birth-k*B from the complete reaction stoichiometry and laws."""
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if (model is None or any(document.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
                             for i in range(document.getNumErrors()))):
        raise ValueError('Unreadable SBML')
    if (model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments()
            or model.isSetConversionFactor() or any(s.isSetConversionFactor() for s in model.getListOfSpecies())):
        raise ValueError('Hidden state updates/conversion factors invalidate this pool proof')
    proteins = {s.getId() for s in model.getListOfSpecies()
                if 'PTEN' in s.getId() and not s.getId().startswith(('m_', 'ag_', 'ig_'))}
    if proteins != set(POOL):
        raise ValueError('The explicit source PTEN protein pool has changed')
    compartment = model.getCompartment('Cytoplasm')
    if (compartment is None or not compartment.getConstant() or not np.isfinite(compartment.getSize())
            or compartment.getSize() <= 0
            or unit_factor(model, compartment.getUnits() or model.getVolumeUnits(), 'litre') != 1
            or unit_factor(model, model.getTimeUnits(), 'second') != 1):
        raise ValueError('Reviewed constant litre/second compartment required')
    initial = []
    for name in POOL:
        species = model.getSpecies(name)
        if (species.getCompartment() != 'Cytoplasm' or species.getConstant() or species.getBoundaryCondition()
                or species.getHasOnlySubstanceUnits() or not species.isSetInitialConcentration()
                or not np.isfinite(species.getInitialConcentration()) or species.getInitialConcentration() < 0
                or unit_factor(model, species.getSubstanceUnits() or model.getSubstanceUnits(), 'mole') != 1e-9):
            raise ValueError('Both pool species must be native cytoplasmic nM concentrations')
        initial.append(species.getInitialConcentration())
    coefficients = {}
    for reaction in model.getListOfReactions():
        found, net = False, 0.
        for sign, references in [(-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())]:
            for reference in references:
                if reference.getSpecies() in POOL:
                    if not reference.getConstant() or reference.isSetStoichiometryMath():
                        raise ValueError('Dynamic pool stoichiometry invalidates conservation')
                    found = True
                    net += sign*reference.getStoichiometry()
        if found:
            coefficients[reaction.getId()] = net
    if coefficients != EXPECTED_STOICHIOMETRY:
        raise ValueError('PTEN source/death/internal pool stoichiometry has changed')
    laws = {
        'vTL102': 'k104_1 * m_PTEN * (EIF4E / (k104_2 + EIF4E)) * Cytoplasm',
        'vTLCd85': 'k228 * PTEN * Cytoplasm',
        'vPd64': 'k2414 * PIP3_PTEN * Cytoplasm',
    }
    for name, formula in laws.items():
        if libsbml.formulaToL3String(model.getReaction(name).getKineticLaw().getMath()) != formula:
            raise ValueError('A source/death kinetic law has changed: '+name)
    parameters = [model.getParameter(name) for name in ['k228', 'k2414']]
    if (any(p is None or not p.getConstant() or not np.isfinite(p.getValue()) or p.getValue() < 0 for p in parameters)
            or parameters[0].getValue() != parameters[1].getValue()):
        raise ValueError('Both pool species must share one nonnegative constant decay rate')
    return {'pool_species': list(POOL), 'pool_stoichiometry': coefficients,
            'common_decay_s_inverse': parameters[0].getValue(), 'cytoplasm_litre': compartment.getSize(),
            'initial_pool_nM': sum(initial), 'source_and_death_laws': laws,
            'parameter_units': {p.getId(): p.getUnits() for p in parameters},
            'scope': 'Numeric source convention: k values lack explicit SBML parameter-unit declarations.'}


def birth_convolution_bounds(times, cumulative, initial, decay):
    """Bound all nonnegative birth schedules consistent with recorded increments.

    Over [a,b], exp(-k*(b-a))*delta_C <= surviving new births <= delta_C.
    Recursing these inequalities needs no interpolated rate or uniform grid.
    """
    times, cumulative = np.asarray(times, float), np.asarray(cumulative, float)
    if (times.ndim != 1 or len(times) < 2 or cumulative.shape != times.shape
            or not np.all(np.isfinite(times)) or not np.all(np.isfinite(cumulative))
            or times[0] != 0 or cumulative[0] != 0 or not np.all(np.diff(times) > 0)
            or np.any(np.diff(cumulative) < 0) or not np.isfinite(initial) or initial < 0
            or not np.isfinite(decay) or decay < 0):
        raise ValueError('Finite increasing zero-origin times and nonnegative gross birth measure required')
    low, high = np.empty_like(times), np.empty_like(times)
    low[0] = high[0] = initial
    for index, (step, births) in enumerate(zip(np.diff(times), np.diff(cumulative)), start=1):
        survival = np.exp(-decay*step)
        low[index] = survival*(low[index-1]+births)
        high[index] = survival*high[index-1]+births
    return low, high


def check_pool(times, cumulative, observed, decay):
    observed = np.asarray(observed, float)
    if observed.shape != np.asarray(times).shape or not np.all(np.isfinite(observed)) or np.any(observed < 0):
        raise ValueError('One finite nonnegative pool value per recorded time is required')
    low, high = birth_convolution_bounds(times, cumulative, observed[0], decay)
    scale = ABSOLUTE_TOLERANCE_MOL + RELATIVE_TOLERANCE*np.maximum.reduce([
        np.full_like(observed, observed[0]), observed, np.asarray(cumulative)])
    violation = np.maximum.reduce([low-observed, observed-high, np.zeros_like(observed)])
    no_birth = bool(np.all(np.asarray(cumulative) == 0))
    exact_off = observed[0]*np.exp(-decay*np.asarray(times))
    return {'passed': bool(np.all(violation <= scale)),
            'maximum_violation_mol': float(np.max(violation)),
            'maximum_normalized_violation': float(np.max(violation/scale)),
            'maximum_bound_width_mol': float(np.max(high-low)),
            'initial_pool_mol': float(observed[0]), 'final_pool_mol': float(observed[-1]),
            'net_pool_change_mol': float(observed[-1]-observed[0]),
            'gross_birth_mol': float(cumulative[-1]),
            'inferred_gross_death_mol': float(cumulative[-1]-(observed[-1]-observed[0])),
            'zero_birth_exact_exponential_test': no_birth,
            'zero_birth_maximum_normalized_error': float(np.max(abs(observed-exact_off)/scale)) if no_birth else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    native = root/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
    run, output = args.run.resolve(), args.output.resolve()
    if output == run or run in output.parents:
        raise ValueError('Audit output must be separate from the retained run')
    if digest(native) != NATIVE_SHA256:
        raise ValueError('Pinned native XML changed')
    source = audit_source(native.read_text())
    summary_path, manifest_path = run/'summary.json', run/'manifest.json'
    summary, manifest = json.loads(summary_path.read_text()), json.loads(manifest_path.read_text())
    if (not summary['passed_chemical_numerical_coupling_checks']
            or manifest['inputs_sha256']['native_sbml'] != NATIVE_SHA256
            or summary['protocol']['native_sbml_sha256'] != NATIVE_SHA256
            or summary['plan_sha256'] != manifest['plan_sha256']):
        raise ValueError('An accepted matching source-run manifest is required')
    snapshots = {str(path): digest(path) for path in [native, summary_path, manifest_path, Path(__file__)]}
    expected_times = np.linspace(0, summary['protocol']['duration_seconds'], summary['protocol']['recorded_times'])
    checks = {}
    for condition in summary['protocol']['conditions']:
        name = condition['name']
        if not re.fullmatch(r'[A-Za-z0-9_]+', name) or name in checks:
            raise ValueError('Unique simple condition names required')
        path = run/(name+'.npz')
        snapshots[str(path)] = digest(path)
        with np.load(path, allow_pickle=False) as trace:
            times, concentrations = trace['times'], trace['concentrations']
            species, cumulative = trace['species'].tolist(), trace['cumulative_birth_mol']
            if (not np.array_equal(times, expected_times) or len(set(species)) != len(species)
                    or concentrations.shape != (len(times), len(species)) or not np.all(np.isfinite(concentrations))):
                raise ValueError('Retained state/time layout differs from the accepted protocol')
            pool = concentrations[:, [species.index(name) for name in POOL]].sum(axis=1)
            pool *= source['cytoplasm_litre']*1e-9
            expected_initial = source['initial_pool_nM']*source['cytoplasm_litre']*1e-9
            if abs(pool[0]-expected_initial) > 1e-14*expected_initial:
                raise ValueError('Retained initial PTEN pool differs from source')
            counter = concentrations[:, species.index('cumulative_PTEN_birth_cytoplasmic_reference')]
            if not np.allclose(counter*source['cytoplasm_litre']*1e-9, cumulative, rtol=1e-13, atol=0):
                raise ValueError('Stored amount and birth-counter coordinate differ')
            report = check_pool(times, cumulative, pool, source['common_decay_s_inverse'])
            report['birth_mode'] = condition['birth_mode']
            if condition['birth_mode'] == 'off' and not report['zero_birth_exact_exponential_test']:
                raise ValueError('Declared birth-off has a nonzero event counter')
            report['initial_bound_fraction'] = float(concentrations[0, species.index('PIP3_PTEN')]/
                concentrations[0, [species.index(item) for item in POOL]].sum())
            checks[name] = report
    if any(digest(path) != sha for path, sha in snapshots.items()):
        raise ValueError('A retained input or audit script changed during the audit')
    passed = all(check['passed'] for check in checks.values())
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'source': source,
               'input_sha256': snapshots, 'plan_sha256': summary['plan_sha256'],
               'absolute_tolerance_mol': ABSOLUTE_TOLERANCE_MOL, 'relative_tolerance': RELATIVE_TOLERANCE,
               'conditions': checks, 'passed': passed, 'source_and_retained_inputs_unchanged': True,
               'independent_experimental_validation': False,
               'interpretation': 'Exact native aggregate pool law plus positive-measure convolution bounds; no rate interpolation, new ODE solve, parameter fitting or metabolic feedback.'}
    output.mkdir(parents=True, exist_ok=False)
    (output/'summary.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': passed, 'output': str(output), 'conditions': checks}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
