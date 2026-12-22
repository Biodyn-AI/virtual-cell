"""Test a delayed growth-response proxy at four human E2F-bound promoters."""
from hashlib import sha256
import math

import libsbml

from vhcell.dusp6_feedback import ACTIVITY
from vhcell.erk_rna_response import SELECTED_SHA
from vhcell.rna_regulation_profiles import PROFILE_DIGESTS

TARGETS = {'CCNA2': 'vTC19', 'CCNE1': 'vTC13', 'CDC25A': 'vTC16', 'CDK1': 'vTC27'}
DRIVER = 'cycle_delayed_growth_activity'
GAIN = 'cycle_shared_rna_gain'


def apply_cycle_gain(source, gain, *, stages=1):
    if sha256(source.encode()).hexdigest() not in (SELECTED_SHA, PROFILE_DIGESTS['mixed']):
        raise ValueError('Unexpected cycle experiment background')
    if not math.isfinite(gain) or not 0 <= gain <= 128:
        raise ValueError('Expected a finite shared gain in [0,128]')
    if stages not in (1, 3):
        raise ValueError('Only the registered one- and three-stage cycle responses are supported')
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    for identifier, value, units in ((GAIN, gain, 'dimensionless'), ('cycle_response_seconds', 28800., 'second')):
        parameter = model.createParameter()
        parameter.setId(identifier)
        parameter.setValue(value)
        parameter.setUnits(units)
        parameter.setConstant(True)

    chain = [('cycle_response', ACTIVITY, DRIVER)]
    if stages == 3:
        chain = [('cycle_stage1', ACTIVITY, 'cycle_growth_stage1'),
                 ('cycle_stage2', 'cycle_growth_stage1', 'cycle_growth_stage2'),
                 ('cycle_response', 'cycle_growth_stage2', DRIVER)]
    for reaction_prefix, upstream, output in chain:
        state = model.createSpecies()
        state.setId(output)
        state.setName('Delayed effective ERK/RSK growth response' if output == DRIVER else output)
        state.setCompartment('Cytoplasm')
        state.setInitialConcentration(0.)
        state.setHasOnlySubstanceUnits(False)
        state.setConstant(False)
        state.setBoundaryCondition(False)
        # The birth and loss together implement an eight-hour relaxation toward
        # its upstream concentration, retaining SBML amount rates.
        for suffix, input_state in (('birth', upstream), ('loss', output)):
            reaction = model.createReaction()
            reaction.setId(reaction_prefix + '_' + suffix)
            reaction.setReversible(False)
            if suffix == 'birth':
                reaction.createModifier().setSpecies(input_state)
                participant = reaction.createProduct()
            else:
                participant = reaction.createReactant()
            participant.setSpecies(output)
            participant.setStoichiometry(1.)
            participant.setConstant(True)
            reaction.createKineticLaw().setMath(libsbml.parseL3Formula(f'Cytoplasm*{input_state}/cycle_response_seconds'))

    for gene, identifier in TARGETS.items():
        reaction = model.getReaction(identifier)
        if reaction.getProduct(0).getSpecies() != 'm_' + gene:
            raise ValueError('Native RNA reaction mismatch for ' + gene)
        reaction.createModifier().setSpecies(DRIVER)
        law = reaction.getKineticLaw()
        native = libsbml.formulaToL3String(law.getMath())
        expr = f'({native})*(1+{GAIN}*{DRIVER}/dusp6_activity_scale)'
        if law.setMath(libsbml.parseL3Formula(expr)) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not install four-promoter gain')
    return libsbml.writeSBMLToString(document)
