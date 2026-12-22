"""Test whether a shared ERK/RSK response explains missing gene-specific RNA regulation."""
from hashlib import sha256
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import minimize_scalar


SELECTED_SHA = 'b4a85772d72180a4caf36ab51e6f798c11c9faa7c037d57d36d11c51c9625cef'


def transcription_map(xml, genes):
    """Find the native birth, volume and loss constant for each real mRNA."""
    species = {s.get('id'):s.get('compartment') for s in xml.iterfind('.//{*}species')}
    volumes = {c.get('id'):float(c.get('size')) for c in xml.iterfind('.//{*}compartment')}
    parameters = {p.get('id'):float(p.get('value')) for p in xml.iterfind('.//{*}parameter')}
    reactions = {r.get('id'):r for r in xml.iterfind('.//{*}reaction')}
    births = {p.get('species'):r.get('id') for r in reactions.values()
              if r.get('id').startswith('vTC') for p in r.iterfind('{*}listOfProducts/{*}speciesReference')
              if float(p.get('stoichiometry'))==1}
    mapping = {}
    for gene in genes:
        rna = 'm_'+gene
        birth = births[rna]
        loss = reactions[birth.replace('vTC','vTCd',1)]
        terms = loss.find('{*}kineticLaw/{*}math/{*}apply')
        ids = [node.text.strip() for node in list(terms)[1:]]
        location = species[rna]
        if (not list(terms)[0].tag.endswith('times') or len(ids)!=3 or ids[1:]!=[rna,location]
                or len(loss.findall('{*}listOfReactants/{*}speciesReference')) != 1
                or loss.find('{*}listOfReactants/{*}speciesReference').get('species') != rna):
            raise ValueError(f'Expected native first-order loss in {location} for {gene}')
        mapping[gene] = (birth,volumes[location],parameters[ids[0]])
    return mapping


def fit_gain(baseline, response, observed, penalty):
    """Frozen-driver RNA fold is affine in gain; fit it on the observed log scale."""
    def objective(gain):
        folds = baseline + gain*response
        if np.any(folds<=0):
            return np.inf
        return float(np.mean(np.log2(folds/observed)**2) + penalty*gain*gain)
    estimate = minimize_scalar(objective, method='bounded', bounds=(-1.,8.), options={'xatol':1e-9})
    if not estimate.success:
        raise ValueError('RNA gain optimization failed')
    return float(min((-1.,estimate.x,8.),key=objective))


def apply_erk_rna_response(source, gains):
    """Install the effective transcription law while retaining native promoter and loss reactions."""
    import libsbml
    from vhcell.dusp6_feedback import ACTIVITY

    if sha256(source.encode()).hexdigest()!=SELECTED_SHA:
        raise ValueError('Expected the locked MYC-corrected MCF10A background')
    mapping = transcription_map(ET.fromstring(source), gains)
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    for gene, value in gains.items():
        if not np.isfinite(value) or not -1 <= value <= 8:
            raise ValueError(f'Unphysical effective transcription gain for {gene}')
        reaction = model.getReaction(mapping[gene][0])
        identifier = 'effective_erk_gain_'+gene
        p = model.createParameter()
        p.setId(identifier); p.setConstant(True); p.setUnits('dimensionless'); p.setValue(value)
        reaction.createModifier().setSpecies(ACTIVITY)
        law = reaction.getKineticLaw()
        native = libsbml.formulaToL3String(law.getMath())
        updated = f'({native})*(1+{identifier}*{ACTIVITY}/dusp6_activity_scale)'
        if law.setMath(libsbml.parseL3Formula(updated)) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not install transcription law for '+gene)
    return libsbml.writeSBMLToString(document)
