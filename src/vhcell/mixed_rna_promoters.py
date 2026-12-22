"""Combine two calibrated, nonnegative RNA birth laws at equal weight in the live cell."""
import xml.etree.ElementTree as ET
import libsbml

from vhcell.broad_rna_promoters import build_broad_rna_sbml, PANEL
from vhcell.erk_rna_response import apply_erk_rna_response, transcription_map


def mixed_rna_sbml(source,gains,foxo_odds,inducible_fraction):
    if set(gains)!=set(PANEL):
        raise ValueError('The mixed profile requires the registered 20-gene panel')
    # Start with the explicit ERK gain branch. Its native coefficients continue
    # to apply to that branch and to any other model rates using those constants.
    specific=libsbml.readSBMLFromString(apply_erk_rna_response(source,gains))
    model=specific.getModel()
    pooled,edits=build_broad_rna_sbml(source,foxo_odds,inducible_fraction)
    shared=libsbml.readSBMLFromString(pooled)
    mapping=transcription_map(ET.fromstring(source),gains)
    for gene in gains:
        identifier=mapping[gene][0]
        reaction=model.getReaction(identifier)
        native_branch=shared.getModel().getReaction(identifier).getKineticLaw().getMath().deepCopy()
        if gene in edits:
            for name,value in zip(edits[gene]['parameter_ids'],edits[gene]['revised']):
                copy=model.getParameter(name).clone()
                copy.setId('pooled_'+name)
                copy.setValue(value)
                if model.addParameter(copy)!=libsbml.LIBSBML_OPERATION_SUCCESS:
                    raise ValueError('Cannot add branch-specific parameter '+name)
                native_branch.renameSIdRefs(name,copy.getId())
        specific_expr=libsbml.formulaToL3String(reaction.getKineticLaw().getMath())
        pooled_expr=libsbml.formulaToL3String(native_branch)
        expression=libsbml.parseL3Formula(f'( ({specific_expr}) + ({pooled_expr}) )/2')
        if reaction.getKineticLaw().setMath(expression)!=libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Cannot update '+identifier)
    return libsbml.writeSBMLToString(specific)
