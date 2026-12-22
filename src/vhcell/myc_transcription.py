"""Optional, resting-rate-preserving calibration of the SPARCED MYC promoter."""
from math import isfinite
from numbers import Real

NATIVE_BASAL = 0.001724363
NATIVE_INDUCIBLE = 0.1
RESTING_BETA_CATENIN_NM = 35.5
HALF_OCCUPANCY_NM = 250.
HILL_EXPONENT = 4.
TRANSCRIPTION_LAW = (
    '(k2820_1 * ag_MYC + k2820_2 * ag_MYC * ((bCATENINnuc / k2820_3)^k2820_4'
    ' / (1 + (bCATENINnuc / k2820_3)^k2820_4))) * Cytoplasm'
)


def anchored_rates(gain_fraction: float) -> tuple[float, float]:
    """Scale the inducible term and transfer its lost resting activity to basal."""
    if (isinstance(gain_fraction, bool) or not isinstance(gain_fraction, Real)
            or not isfinite(gain_fraction) or not 0 <= gain_fraction <= 1):
        raise ValueError('MYC inducible gain fraction must be a finite number in [0, 1]')
    bound_ratio = (RESTING_BETA_CATENIN_NM / HALF_OCCUPANCY_NM) ** HILL_EXPONENT
    resting_occupancy = bound_ratio / (1. + bound_ratio)
    inducible = NATIVE_INDUCIBLE * gain_fraction
    basal = NATIVE_BASAL + (NATIVE_INDUCIBLE - inducible) * resting_occupancy
    return basal, inducible


def apply_myc_gain_sbml(sbml: str, gain_fraction: float) -> str:
    """Adjust exactly two native constants and retain other installed model edits."""
    import libsbml

    basal, inducible = anchored_rates(gain_fraction)
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if model is None:
        raise ValueError('An SBML model is required')
    reaction = model.getReaction('vTC100')
    beta = model.getSpecies('bCATENINnuc')
    if (reaction is None or reaction.getKineticLaw() is None
            or libsbml.formulaToL3String(reaction.getKineticLaw().getMath()) != TRANSCRIPTION_LAW
            or reaction.getNumProducts() != 1 or reaction.getProduct(0).getSpecies() != 'm_MYC'
            or reaction.getProduct(0).getStoichiometry() != 1.
            or beta is None or beta.getCompartment() != 'Nucleus'
            or beta.getInitialConcentration() != RESTING_BETA_CATENIN_NM):
        raise ValueError('Expected native MYC transcription and resting nuclear beta-catenin')
    expected = (NATIVE_BASAL, NATIVE_INDUCIBLE, HALF_OCCUPANCY_NM, HILL_EXPONENT)
    for index, value in enumerate(expected, start=1):
        parameter = model.getParameter(f'k2820_{index}')
        if parameter is None or parameter.getValue() != value:
            raise ValueError('Expected unmodified native MYC promoter parameters')
    if gain_fraction == 1.:
        return sbml
    for name, value in (('k2820_1', basal), ('k2820_2', inducible)):
        if model.getParameter(name).setValue(value) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not set '+name)
    return libsbml.writeSBMLToString(document)
