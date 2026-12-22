"""Optional effective promoter repression of native FOS transcription in SPARCED."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import libsbml

AVAILABLE = "fos_available_promoter"
NATIVE_BIRTH_SHA256 = "aa6926e9ce0480c7c2a95f0101295c2d0bb2c33a78e766f458e3878aa5ea685d"


@dataclass(frozen=True)
class FosRefractory:
    silencing_per_second: float
    recovery_per_second: float

    def __post_init__(self):
        for rate in (self.silencing_per_second, self.recovery_per_second):
            if not isfinite(rate) or rate < 0:
                raise ValueError("FOS promoter rates must be finite and nonnegative")


def build_fos_sbml(source: str, settings: FosRefractory) -> str:
    """Apply one surgical FOS birth edit to a compatible, optionally revised SBML."""
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    if model is None or model.getReaction("vTC98") is None:
        raise ValueError("Missing native FOS transcription reaction")
    birth = model.getReaction("vTC98")
    law = birth.getKineticLaw()
    formula = libsbml.formulaToL3String(law.getMath()) if law and law.getMath() else ""
    if sha256(formula.encode()).hexdigest() != NATIVE_BIRTH_SHA256:
        raise ValueError("FOS transcription differs from the pinned native reaction")
    ap1 = model.getSpecies("pcFos_cJun")
    if ap1 is None or not isfinite(ap1.getInitialConcentration()) or ap1.getInitialConcentration() <= 0:
        raise ValueError("A positive native resting nuclear phospho-FOS–JUN stock is required")
    parameters = (
        ("fos_silencing_rate", settings.silencing_per_second, "hertz"),
        ("fos_recovery_rate", settings.recovery_per_second, "hertz"),
        ("fos_resting_ap1", ap1.getInitialConcentration(), "nM"),
        ("fos_availability_scale", 1.0, "nM"),
    )
    new_ids = [AVAILABLE, "fos_promoter_recovery", "fos_promoter_loss"] + [p[0] for p in parameters]
    if any(model.getElementBySId(name) is not None for name in new_ids):
        raise ValueError("FOS promoter IDs are already present")
    for name, value, units in parameters:
        parameter = model.createParameter()
        parameter.setId(name)
        parameter.setValue(value)
        parameter.setUnits(units)
        parameter.setConstant(True)

    # The concentration-valued coordinate divided by 1 nM is the available
    # promoter fraction. The closed interval [0, 1] is flow-invariant.
    activity = model.createSpecies()
    activity.setId(AVAILABLE)
    activity.setName("Available FOS promoter fraction times 1 nM")
    activity.setCompartment("Cytoplasm")
    activity.setInitialConcentration(1.0)
    activity.setHasOnlySubstanceUnits(False)
    activity.setConstant(False)
    activity.setBoundaryCondition(False)
    threshold = "piecewise(pcFos_cJun, pcFos_cJun > fos_resting_ap1, fos_resting_ap1)"
    ap1_excess = f"(1 - fos_resting_ap1/{threshold})"
    for name, production, rate in (
        ("fos_promoter_recovery", True, "fos_recovery_rate*fos_availability_scale"),
        ("fos_promoter_loss", False, f"{AVAILABLE}*(fos_recovery_rate + fos_silencing_rate*{ap1_excess})"),
    ):
        reaction = model.createReaction()
        reaction.setId(name)
        reaction.setReversible(False)
        participant = reaction.createProduct() if production else reaction.createReactant()
        participant.setSpecies(AVAILABLE)
        participant.setStoichiometry(1)
        participant.setConstant(True)
        if not production:
            reaction.createModifier().setSpecies("pcFos_cJun")
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula(f"Cytoplasm*{rate}"))
    birth.createModifier().setSpecies(AVAILABLE)
    law.setMath(libsbml.parseL3Formula(f"({formula})*{AVAILABLE}/fos_availability_scale"))
    return libsbml.writeSBMLToString(document)
