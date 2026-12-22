"""Optional MYC protein scenarios anchored to the published MCF10A 20-minute turnover."""
SCENARIOS = ('current', 'turnover_only', 'turnover_balanced')


def kinetic_scales(scenario):
    """Return loss and synthesis multipliers relative to the native 10-minute pool."""
    factors = {'current': (1., 1.), 'turnover_only': (.5, 1.), 'turnover_balanced': (.5, .5)}
    if scenario not in factors:
        raise ValueError('Unknown MYC protein kinetics scenario: '+str(scenario))
    return factors[scenario]


def apply_myc_protein_kinetics_sbml(sbml, scenario):
    """Slow MYC clearance, optionally scaling synthesis to preserve the resting balance."""
    import libsbml

    loss, synthesis = kinetic_scales(scenario)
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if model is None:
        raise ValueError('Expected an SBML model')
    expected_laws = {'vTL100': 'k102_1 * m_MYC * (EIF4E / (k102_2 + EIF4E)) * Cytoplasm',
                     'vTLCd83': 'k226 * cMyc * Cytoplasm'}
    for name, expected in expected_laws.items():
        reaction = model.getReaction(name)
        if (reaction is None or reaction.getKineticLaw() is None
                or libsbml.formulaToL3String(reaction.getKineticLaw().getMath()) != expected):
            raise ValueError('Unexpected MYC protein reaction: '+name)
    protein = model.getSpecies('cMyc')
    if protein is None or protein.getCompartment() != 'Nucleus':
        raise ValueError('Expected a nuclear cMyc pool')
    for name, volume in (('Nucleus', 1.75e-12), ('Cytoplasm', 5.25e-12)):
        compartment = model.getCompartment(name)
        if compartment is None or compartment.getSize() != volume:
            raise ValueError('MYC half-life conversion assumes native nuclear and cytoplasmic volumes')
    factors = (('k226', .0003850818, loss), ('k102_1', 39.40506, synthesis))
    for name, native, _ in factors:
        parameter = model.getParameter(name)
        if parameter is None or parameter.getValue() != native:
            raise ValueError('Expected native MYC protein parameter: '+name)
    if scenario == 'current':
        return sbml
    for name, native, factor in factors:
        if model.getParameter(name).setValue(native * factor) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not update '+name)
    return libsbml.writeSBMLToString(document)
