"""A source-specific PIP3-generation ablation, without drug-dose equivalence."""

import hashlib
import math

import libsbml

# Each listed complex contains one PIP3 except the AKT/PDK1 complex, which
# combines two separately PIP3-bound proteins. This is a source topology audit,
# not a conversion of the signaling model into a complete lipid mass balance.
PIP3_WEIGHTS = {
    'PIP3': 1, 'PIP3_AKT': 1, 'PIP3_PDK1': 1, 'PIP3_pAKT': 1,
    'PIP3_ppAKT': 1, 'PIP3_PTEN': 1, 'PIP3_AKT_PIP3_PDK1': 2,
    'PIP3_pAKT_mTORC2': 1,
}


def _names(node):
    names = {node.getName()} if node.isName() else set()
    for index in range(node.getNumChildren()):
        names.update(_names(node.getChild(index)))
    return names


def ablate_pip3_generation(sbml):
    """Set exactly 30 unique source production constants to zero on a copy.

    Retain initial PIP3 and its release from complexes. Simply removing every
    reaction producing free PIP3 would incorrectly remove redistribution too.
    Reject a changed topology, hidden parameter owner or dynamic parameter.
    """
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if model is None or model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments():
        raise ValueError('This source-specific intervention requires an explicit autonomous reaction model')
    if ({s.getId() for s in model.getListOfSpecies() if 'PIP3' in s.getId()} != set(PIP3_WEIGHTS)
            or any(model.getSpecies(key).getCompartment() != 'Cytoplasm' for key in PIP3_WEIGHTS)):
        raise ValueError('PIP3 moiety species differ from the reviewed source topology')
    compartment = model.getCompartment('Cytoplasm')
    if not compartment.getConstant() or not math.isfinite(compartment.getSize()) or compartment.getSize() <= 0:
        raise ValueError('A finite positive constant cytoplasmic volume is required')
    owners = {'vRP30_' + str(i + 1): 'k' + str(1507 + i) for i in range(29)}
    owners['vP183'] = 'k1811'
    moiety_changes, parameter_users = {}, {key: [] for key in owners.values()}
    for reaction in model.getListOfReactions():
        change = sum(PIP3_WEIGHTS.get(s.getSpecies(), 0) * s.getStoichiometry()
                     for s in reaction.getListOfProducts()) - sum(
                     PIP3_WEIGHTS.get(s.getSpecies(), 0) * s.getStoichiometry()
                     for s in reaction.getListOfReactants())
        if change:
            moiety_changes[reaction.getId()] = change
        law = reaction.getKineticLaw()
        if law is None or law.getMath() is None:
            raise ValueError('Every source reaction must have an explicit kinetic law')
        local_ids = {parameter.getId() for parameter in law.getListOfLocalParameters()}
        local_ids.update(parameter.getId() for parameter in law.getListOfParameters())
        if local_ids & set(parameter_users):
            raise ValueError('A local parameter shadows an intervention target')
        # A reverse/signed sink could generate this moiety despite its negative
        # stoichiometry. Require the reviewed irreversible, positive mass-action
        # form, conditional on nonnegative physical species concentrations.
        if change < 0:
            factors = libsbml.formulaToL3String(law.getMath()).split(' * ')
            parameter = model.getParameter(factors[0])
            if (reaction.getReversible() or reaction.getNumReactants() != 1
                    or len(factors) != 3 or factors[1:] != [reaction.getReactant(0).getSpecies(), 'Cytoplasm']
                    or parameter is None or parameter.getId() in local_ids or not parameter.getConstant()
                    or not math.isfinite(parameter.getValue()) or parameter.getValue() < 0):
                raise ValueError('A PIP3-removal reaction lacks a nonnegative reviewed rate')
        for parameter in _names(law.getMath()) & set(parameter_users):
            parameter_users[parameter].append(reaction.getId())
    if {key for key, value in moiety_changes.items() if value > 0} != set(owners):
        raise ValueError('The complete set of PIP3 generation reactions differs')
    changes = []
    for rid, pid in owners.items():
        reaction, parameter = model.getReaction(rid), model.getParameter(pid)
        if (parameter is None or not parameter.getConstant() or not math.isfinite(parameter.getValue())
                or not parameter.getValue() > 0
                or parameter_users[pid] != [rid] or reaction.getReversible()
                or moiety_changes[rid] != 1 or reaction.getNumReactants() != 1):
            raise ValueError('Generation parameter ownership/topology differs: ' + rid)
        expected_law = pid + ' * ' + reaction.getReactant(0).getSpecies() + ' * Cytoplasm'
        if libsbml.formulaToL3String(reaction.getKineticLaw().getMath()) != expected_law:
            raise ValueError('Generation law differs: ' + rid)
        changes.append({'reaction': rid, 'parameter': pid, 'old_value': parameter.getValue(), 'new_value': 0})
        parameter.setValue(0)
    candidate = libsbml.writeSBMLToString(document)
    # Undo on the private document and compare canonical serialization. This
    # catches unintended changes without mistaking XML formatting for biology.
    for change in changes:
        model.getParameter(change['parameter']).setValue(change['old_value'])
    if libsbml.writeSBMLToString(document) != libsbml.writeSBMLToString(libsbml.readSBMLFromString(sbml)):
        raise ValueError('The intervention changed content beyond the declared parameters')
    return candidate, {'changes': changes, 'moiety_weights': PIP3_WEIGHTS,
        'positive_moiety_reactions': sorted(owners), 'all_nonzero_moiety_changes': moiety_changes,
        'native_sha256': hashlib.sha256(sbml.encode()).hexdigest(),
        'candidate_sha256': hashlib.sha256(candidate.encode()).hexdigest(),
        'scope': 'Complete source PIP3-generation ablation on nonnegative physical concentrations; retained initial pools and redistribution; no drug/dose equivalence.'}
