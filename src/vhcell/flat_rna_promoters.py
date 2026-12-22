"""Install bounded growth-dependent rates on identifier-resolved constitutive RNAs."""
from hashlib import sha256
import math
import re
import xml.etree.ElementTree as ET

import libsbml

from vhcell.erk_rna_response import transcription_map

PARENT_SHA = '91e4c1355e375cf32eeb2c0cf6a5709e7e97efc39d422fdeccf6a4ab03bf4fe8'
PANEL_SHA = 'fdee9facbb5d01c84f53bbf6393598677efe301cd649b8bde744fb1dde92b187'
LIMIT = 8.


def gain_id(gene):
    return 'flat_response_gain_' + gene


def constitutive_rates(source, genes):
    """Verify native promoter structure and return birth and RNA loss rates per second."""
    panel = ''.join(gene+'\n' for gene in sorted(genes))
    if sha256(source.encode()).hexdigest() != PARENT_SHA or sha256(panel.encode()).hexdigest() != PANEL_SHA:
        raise ValueError('Unexpected parent model or constitutive RNA roster')
    coordinates = transcription_map(ET.fromstring(source), genes)
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    rates = {}
    for gene, (reaction, _, loss) in sorted(coordinates.items()):
        promoter = 'ag_' + gene
        law = libsbml.formulaToL3String(model.getReaction(reaction).getKineticLaw().getMath())
        match = re.fullmatch(r'\((k\d+_1) \* '+promoter+r' \+ k\d+_2 \* '+promoter+
                             r' \* 0\) \* (Cytoplasm|Nucleus)', law)
        if not match or match[2] != model.getSpecies('m_'+gene).getCompartment():
            raise ValueError('Unexpected constitutive RNA amount rate for '+gene)
        birth = model.getParameter(match[1]).getValue()
        if not all(math.isfinite(k) and k > 0 for k in (birth, loss)):
            raise ValueError('Invalid concentration rate for '+gene)
        rates[gene] = reaction, birth, loss
    return rates


def apply_flat_promoters(source, gains, *, transient=None):
    from vhcell.dusp6_feedback import ACTIVITY
    from vhcell.e2f_cycle_promoters import DRIVER
    if gains.get('CDH1') != 0 or any(not math.isfinite(b) or abs(b) > LIMIT for b in gains.values()):
        raise ValueError('Require zero quarantined CDH1 gain and finite bounded responses')
    if transient is not None and (transient.keys() != gains.keys() or transient['CDH1'] != 0 or
            any(not math.isfinite(c) or abs(c) > 4. for c in transient.values())):
        raise ValueError('Invalid transient roster or gain outside the registered bounds')
    coordinates = constitutive_rates(source, gains)
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    for gene, (reaction_id, _, _) in coordinates.items():
        if gene == 'CDH1':
            continue
        parameter = model.createParameter()
        parameter.setId(gain_id(gene))
        parameter.setUnits('dimensionless')
        parameter.setConstant(True)
        parameter.setValue(gains[gene])
        reaction = model.getReaction(reaction_id)
        reaction.createModifier().setSpecies(DRIVER)
        law = reaction.getKineticLaw()
        native = libsbml.formulaToL3String(law.getMath())
        stimulus = f'{gain_id(gene)}*{DRIVER}'
        if transient is not None:
            fast_id = 'flat_transient_gain_' + gene
            fast_parameter = model.createParameter()
            fast_parameter.setId(fast_id)
            fast_parameter.setUnits('dimensionless')
            fast_parameter.setConstant(True)
            fast_parameter.setValue(transient[gene])
            reaction.createModifier().setSpecies(ACTIVITY)
            stimulus = f'({stimulus}+{fast_id}*({ACTIVITY}-{DRIVER}))'
        expr = f'({native})*exp({stimulus}/dusp6_activity_scale)'
        if law.setMath(libsbml.parseL3Formula(expr)) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not install growth-sensitive RNA synthesis for '+gene)
    return libsbml.writeSBMLToString(document)
