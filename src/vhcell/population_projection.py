"""Conditional fixed-identical-cell projection onto one shared medium.

Only the extracellular compartment size changes. Returned XML stays in memory;
source/candidate hashes and the context suffice to rebuild it. This supplies
neither a measured culture density nor growth, heterogeneity or bulk decay.
"""

import hashlib
import math
from numbers import Integral, Real

import libsbml

NATIVE_SHA256 = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
NATIVE_SOURCE_AUDIT_SHA256 = 'a93166d9174cd6677c3b2093ce806a98e9292660b4273c999743fbc90598a380'
DORMANT_REMOVALS = ('k170', 'k190', 'k191', 'k192', 'k193', 'k194', 'k195', 'k196')


def _context(cells, medium_volume_litre):
    if isinstance(cells, bool) or not isinstance(cells, Integral) or cells <= 0:
        raise ValueError('A fixed positive integer cell count is required')
    if isinstance(medium_volume_litre, bool) or not isinstance(medium_volume_litre, Real):
        raise ValueError('An explicit positive finite medium volume in litres is required')
    try:
        volume = float(medium_volume_litre)
        effective = volume/int(cells)
    except (OverflowError, ValueError) as error:
        raise ValueError('The medium volume per cell must be numerically resolved') from error
    if not math.isfinite(volume) or volume <= 0 or not math.isfinite(effective) or effective <= 0:
        raise ValueError('The medium volume and per-cell share must be finite positive values')
    return int(cells), volume, effective


def _names(node):
    # rateOf(E) can depend on Ve without spelling Ve in the kinetic law.
    # Delays likewise need a history contract beyond the fixed-state proof.
    if node.getType() in {libsbml.AST_FUNCTION_RATE_OF, libsbml.AST_FUNCTION_DELAY}:
        raise ValueError('Derivative or delayed kinetic dependencies are unsupported')
    return ({node.getName()} if node.isName() else set()).union(
        *(_names(node.getChild(index)) for index in range(node.getNumChildren())))


def _unit_factor(model, identifier, kind):
    if identifier == kind: return 1.
    definition = model.getUnitDefinition(identifier)
    if definition is None or definition.getNumUnits() != 1: return None
    unit = definition.getUnit(0)
    if libsbml.UnitKind_toString(unit.getKind()) != kind or unit.getExponent() != 1: return None
    return unit.getMultiplier()*10.**unit.getScale()


def project_population(sbml, *, cells, medium_volume_litre):
    """Return a Ve-only projection and explicit per-cell/shared-well ownership.

    Supported sources have constant reaction stoichiometry and volumes, with
    no hidden assignments or extracellular-volume symbols in any rate law.
    Extracellular initial concentrations remain intensive. A generic source
    retains the caller's interpretation of its reaction ownership; the native
    factory additionally authenticates the reviewed biological source profile.
    """
    cells, medium, effective = _context(cells, medium_volume_litre)
    if not isinstance(sbml, str): raise ValueError('An explicit SBML source string is required')
    document = libsbml.readSBMLFromString(sbml); model = document.getModel()
    if model is None or any(document.getError(index).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
            for index in range(document.getNumErrors())):
        raise ValueError('Readable supported SBML is required')
    if (any([model.getNumRules(), model.getNumEvents(), model.getNumInitialAssignments(),
             model.getNumFunctionDefinitions(), model.getNumConstraints(), model.getNumPlugins()])
            or model.isSetConversionFactor()
            or any(species.isSetConversionFactor() for species in model.getListOfSpecies())):
        raise ValueError('Hidden writes, assignments, functions, plugins or conversion factors are unsupported')
    extracellular = model.getCompartment('Extracellular')
    if extracellular is None: raise ValueError('An explicit Extracellular compartment is required')
    if (any(not compartment.getConstant() or not compartment.isSetSize()
            or not math.isfinite(compartment.getSize()) or compartment.getSize() <= 0
            or _unit_factor(model, compartment.getUnits() or model.getVolumeUnits(), 'litre') != 1
            for compartment in model.getListOfCompartments())
            or _unit_factor(model, model.getTimeUnits(), 'second') != 1
            or (model.isSetExtentUnits() and _unit_factor(model, model.getExtentUnits(), 'mole') != 1e-9)
            or any(_unit_factor(model, species.getSubstanceUnits() or model.getSubstanceUnits(), 'mole') != 1e-9
                   for species in model.getListOfSpecies())):
        raise ValueError('Positive constant litre volumes and uniform nmol/second source units are required')
    external_ids = []
    for species in model.getListOfSpecies():
        if species.getCompartment() != 'Extracellular': continue
        if (species.getConstant() or species.getBoundaryCondition() or species.getHasOnlySubstanceUnits()
                or not species.isSetInitialConcentration() or species.isSetInitialAmount()
                or not math.isfinite(species.getInitialConcentration()) or species.getInitialConcentration() < 0):
            raise ValueError('External states require finite nonnegative dynamic initial concentrations, without clamps or initial amounts')
        external_ids.append(species.getId())
    if not external_ids: raise ValueError('An extracellular concentration inventory is required')
    reaction_ids = {reaction.getId() for reaction in model.getListOfReactions()}
    for reaction in model.getListOfReactions():
        law = reaction.getKineticLaw()
        if law is None or law.getMath() is None: raise ValueError('Every source reaction needs explicit kinetics')
        names = _names(law.getMath())
        if 'Extracellular' in names or names & reaction_ids:
            raise ValueError('Extracellular-volume kinetics or hidden reaction-rate dependencies invalidate this projection')
        for references in [reaction.getListOfReactants(), reaction.getListOfProducts()]:
            if any(not ref.getConstant() or ref.isSetStoichiometryMath() for ref in references):
                raise ValueError('Constant explicit source stoichiometry is required')
    original_volume = extracellular.getSize()
    scale = original_volume/effective
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('The source-relative extracellular derivative scale must be resolved')
    canonical_source = libsbml.writeSBMLToString(document)
    extracellular.setSize(effective)
    candidate = sbml if effective == original_volume else libsbml.writeSBMLToString(document)
    restored = libsbml.readSBMLFromString(candidate)
    restored.getModel().getCompartment('Extracellular').setSize(original_volume)
    if libsbml.writeSBMLToString(restored) != canonical_source:
        raise ValueError('A change beyond the extracellular compartment size occurred')
    digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
    return candidate, {
        'cells': cells, 'medium_volume_litre': medium,
        'source_extracellular_volume_litre': original_volume,
        'effective_extracellular_volume_litre': effective,
        'source_relative_extracellular_RHS_scale': scale,
        'extracellular_species': sorted(external_ids),
        'source_sha256': digest(sbml), 'candidate_sha256': digest(candidate),
        'libsbml_version': libsbml.getLibSBMLDottedVersion(),
        'only_extracellular_size_changed': True, 'canonical_restoration_verified': True,
        'native_source_profile': False,
        'external_amount_ownership': 'per-cell allocated share of one shared well',
        'true_shared_well_amount': 'N times allocated external amount = Vmedium*c*1e-9 mol',
        'fixed_state_intracellular_RHS_and_all_extents_unchanged': True,
        'culture_match_or_density_inferred': False,
        'scope': 'Fixed identical deterministic cells, one constant homogeneous medium; no growth, dilution, heterogeneous population or new bulk chemistry.',
    }


def project_native_population(sbml, *, cells, medium_volume_litre):
    """Authenticate the native profile, including all eight dormant removals."""
    if not isinstance(sbml, str) or hashlib.sha256(sbml.encode()).hexdigest() != NATIVE_SHA256:
        raise ValueError('The pinned native source is required')
    candidate, metadata = project_population(sbml, cells=cells, medium_volume_litre=medium_volume_litre)
    document = libsbml.readSBMLFromString(sbml); model = document.getModel()
    for name in DORMANT_REMOVALS:
        parameter = model.getParameter(name)
        if parameter is None or not parameter.getConstant() or parameter.getValue() != 0:
            raise ValueError('All native extracellular-only removals must stay dormant')
    if set(metadata['extracellular_species']) != {'L', 'E', 'H', 'HGF', 'P', 'F', 'I', 'INS'}:
        raise ValueError('The complete native extracellular inventory is required')
    metadata.update({'native_source_profile': True,
        'native_source_audit_sha256': NATIVE_SOURCE_AUDIT_SHA256,
        'dormant_removals_preserved': {name: 0. for name in DORMANT_REMOVALS}})
    return candidate, metadata


def extracellular_amounts(concentrations_nM, projection):
    """Report allocated and true well amounts without changing concentration."""
    cells, medium, effective = _context(projection['cells'], projection['medium_volume_litre'])
    names = projection['extracellular_species']
    if (effective != projection['effective_extracellular_volume_litre']
            or not concentrations_nM or set(concentrations_nM) != set(names) or len(set(names)) != len(names)):
        raise ValueError('The exact projected extracellular inventory and context are required')
    concentrations, allocated, well = {}, {}, {}
    for name, value in concentrations_nM.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError('Finite nonnegative external concentrations in nM are required')
        concentration = float(value)
        per_cell, shared = concentration*effective*1e-9, concentration*medium*1e-9
        if (not all(math.isfinite(number) for number in [concentration, per_cell, shared]) or concentration < 0
                or (value != 0 and (concentration == 0 or per_cell == 0 or shared == 0))):
            raise ValueError('Concentrations and both amount coordinates must remain finite and resolved')
        concentrations[name], allocated[name], well[name] = concentration, per_cell, shared
    return {'shared_concentration_nM': concentrations, 'per_cell_allocated_mol': allocated,
            'shared_well_mol': well, 'cells': cells, 'compartment_ownership': projection['external_amount_ownership']}
