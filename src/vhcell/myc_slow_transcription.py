"""A candidate delayed, ERK/RSK-responsive contribution to live MYC transcription."""
from hashlib import sha256
import math

import libsbml

SELECTED_SHA='b4a85772d72180a4caf36ab51e6f798c11c9faa7c037d57d36d11c51c9625cef'


def apply_slow_myc_sbml(source, tau_hours, gain):
    if not math.isfinite(tau_hours) or tau_hours<=0 or not math.isfinite(gain) or gain<0:
        raise ValueError('Use a finite positive time scale and nonnegative gain')
    if sha256(source.encode()).hexdigest()!=SELECTED_SHA:
        raise ValueError('This candidate builds on the selected MCF10A EGF profile')
    doc=libsbml.readSBMLFromString(source)
    model=doc.getModel()
    for name,value,unit in [('myc_delay_tau',tau_hours*3600,'second'),('myc_delay_gain',gain,'dimensionless')]:
        parameter=model.createParameter()
        parameter.setId(name)
        parameter.setValue(value)
        parameter.setUnits(unit)
        parameter.setConstant(True)
    upstream='dusp6_inducible_activity'
    for i in (1,2):
        name=f'myc_delay_{i}'
        species=model.getSpecies('dusp6_inducible_activity').clone()
        species.setId(name)
        species.setName('Effective delayed MYC response stage '+str(i))
        species.setInitialConcentration(0.)
        model.addSpecies(species)
        # Parallel birth and loss reactions preserve nonnegative coordinates and
        # keep the source activity free of a synthetic consumption term.
        for production in (True,False):
            reaction=model.createReaction()
            reaction.setId(f"myc_delay_{'birth' if production else 'loss'}_{i}")
            reaction.setReversible(False)
            participant=reaction.createProduct() if production else reaction.createReactant()
            participant.setSpecies(name)
            participant.setStoichiometry(1.)
            participant.setConstant(True)
            if production:
                reaction.createModifier().setSpecies(upstream)
            argument=upstream if production else name
            reaction.createKineticLaw().setMath(libsbml.parseL3Formula(f'Cytoplasm*{argument}/myc_delay_tau'))
        upstream=name
    reaction=model.getReaction('vTC100')
    reaction.createModifier().setSpecies(upstream)
    law=reaction.getKineticLaw()
    original=libsbml.formulaToL3String(law.getMath())
    law.setMath(libsbml.parseL3Formula(f'({original})*(1+myc_delay_gain*{upstream}/dusp6_activity_scale)'))
    return libsbml.writeSBMLToString(doc)
