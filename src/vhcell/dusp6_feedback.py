"""Construct the optional delayed DUSP6 feedback variant from pinned SPARCED SBML."""
from hashlib import sha256
import libsbml

from vhcell.dusp6_memory import Dusp6Memory

ACTIVITY = "dusp6_inducible_activity"
SOURCE_SHA256 = "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c"


def build_feedback_sbml(source: str, settings: Dusp6Memory) -> str:
    """Change the transcription law only; downstream reactions see the live RNA state."""
    if sha256(source.encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError("The DUSP6 feedback variant requires the pinned SPARCEDo4a_v1 source")
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    for name, value, units in [
            ("dusp6_resting_H", settings.resting_H, "dimensionless"),
            ("dusp6_induction_gain", settings.gain_per_source_second, "hertz"),
            ("dusp6_response_time", settings.tau_seconds, "second"),
            ("dusp6_activity_scale", 1.0, "nM")]:
        parameter = model.createParameter()
        parameter.setId(name)
        parameter.setValue(value)
        parameter.setUnits(units)
        parameter.setConstant(True)

    # The effective activity is stored in a concentration coordinate for the
    # native solver. Dividing by its 1 nM scale recovers the dimensionless state.
    activity = model.createSpecies()
    activity.setId(ACTIVITY)
    activity.setName("Effective DUSP6 inducible activity (fraction times 1 nM)")
    activity.setCompartment("Cytoplasm")
    activity.setInitialConcentration(0.)
    activity.setHasOnlySubstanceUnits(False)
    activity.setConstant(False)
    activity.setBoundaryCondition(False)

    z = "((ppERKnuc/k2812_3)^k2812_4 + (pRSKnuc/k2812_5)^k2812_6)"
    hill = f"({z}/(1+{z}))"
    # Keeping the denominator positive also defines the exact zero-input case.
    denominator = f"piecewise({hill}, {hill} > dusp6_resting_H, dusp6_resting_H)"
    target = f"(1 - dusp6_resting_H/{denominator})"
    basal_drive = f"piecewise({hill}, {hill} <= dusp6_resting_H, dusp6_resting_H)"
    for name, kind, modifiers, rate in [
            ("dusp6_activity_birth", "birth", ("ppERKnuc", "pRSKnuc"), f"dusp6_activity_scale*{target}"),
            ("dusp6_activity_loss", "loss", (), ACTIVITY)]:
        reaction = model.createReaction()
        reaction.setId(name)
        reaction.setReversible(False)
        participant = reaction.createProduct() if kind == "birth" else reaction.createReactant()
        participant.setSpecies(ACTIVITY)
        participant.setStoichiometry(1.)
        participant.setConstant(True)
        for modifier in modifiers:
            reaction.createModifier().setSpecies(modifier)
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula(f"Cytoplasm*{rate}/dusp6_response_time"))
    birth = model.getReaction("vTC92")
    birth.createModifier().setSpecies(ACTIVITY)
    law = f"Cytoplasm*ag_DUSP6*(k2812_1 + k2812_2*{basal_drive} + dusp6_induction_gain*{ACTIVITY}/dusp6_activity_scale)"
    birth.getKineticLaw().setMath(libsbml.parseL3Formula(law))
    return libsbml.writeSBMLToString(document)
