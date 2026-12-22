"""Registered precursor-informed and FOXO3 RNA kinetics in the MCF10A model."""
from hashlib import sha256
import math

import libsbml

from vhcell.flat_rna_promoters import apply_flat_promoters,constitutive_rates


KINETICS_DIGESTS = {
    'flat90-precursor':'94cef9f03640871fa42837e250734f3535a4fb6d6aae161fe755943485bff439',
    'flat90-synthesis':'51100a5e0a19857962bf19d87dbcacd5309d2b7d732a574151d8c3c4b7cec455',
    'flat90-foxo3':'df472eb2449ff32926caa7080b933eb10ff15f88583bf69b242b78a3366d5de2',
    'flat90-foxo3-turnover':'f61b7dd423d21989d6d26334685cb26302a04c17314a024fa80ef65212cc33a9',
}
KINETICS_FITS = {
    'flat90-precursor':'flat90_precursor_candidate_fit.json.gz',
    'flat90-synthesis':'flat90_synthesis_candidate_fit.json.gz',
    'flat90-foxo3':'foxo3_suppressive_all.json.gz',
    'flat90-foxo3-turnover':'foxo3_turnover_all.json.gz',
}
KINETICS_FIT_DIGESTS = {
    'flat90_precursor_candidate_fit.json.gz':'e739397d1be1914f69a9d15554dbb43779af1331c7f39bed99e409e982434ae7',
    'flat90_synthesis_candidate_fit.json.gz':'e42e68f7813777bb4b35e2a8090559844975cd59a6985b9b1b75be03438b1655',
    'foxo3_suppressive_all.json.gz':'1d45eb5da91c14af774e523e145b07398cf045077f9f7f63e97163206a4e5b11',
    'foxo3_turnover_all.json.gz':'0dda57a294cb6f66973212f7d9dde10f845e2710eb280d559f428e7a7d6e34c2',
}
TRANSIENT_PARENT = '39aa16848bd98ab8c1775fb9492ffba382188f65760bca3ace9d34a820b9d7c7'


def apply_turnover(source,rates,multipliers):
    # Scaling birth and loss together preserves the steady stock at a fixed upstream input.
    if not multipliers:
        return source
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    for gene,value in sorted(multipliers.items()):
        if gene not in rates or gene=='CDH1' or not math.isfinite(value) or not .25<=value<=4.:
            raise ValueError('Unexpected effective turnover multiplier for '+gene)
        name = 'flat_turnover_factor_'+gene
        if model.getParameter(name) is not None:
            raise ValueError('Turnover already applied to '+gene)
        p = model.createParameter()
        p.setId(name)
        p.setConstant(True)
        p.setUnits('dimensionless')
        p.setValue(value)
        birth = rates[gene][0]
        for reaction in (birth,birth.replace('vTC','vTCd',1)):
            law = model.getReaction(reaction).getKineticLaw()
            original = libsbml.formulaToL3String(law.getMath())
            if law.setMath(libsbml.parseL3Formula(f'({original})*{name}'))!=libsbml.LIBSBML_OPERATION_SUCCESS:
                raise ValueError('Cannot scale native RNA reaction '+reaction)
    return libsbml.writeSBMLToString(document)


def build_kinetics_profile(mixed_cycle,profile,fit):
    from vhcell.e2f_cycle_promoters import TARGETS
    if fit['parent_sha256']!=TRANSIENT_PARENT or fit['sbml_sha256']!=KINETICS_DIGESTS[profile]:
        raise ValueError('RNA kinetics calibration does not match its registered model')
    source = apply_flat_promoters(mixed_cycle,fit['gains'],transient=fit['transient_gains'])
    rates = constitutive_rates(mixed_cycle,fit['gains']) if fit['rate_multipliers'] else {}
    model = apply_turnover(source,rates,fit['rate_multipliers'])
    if sha256(model.encode()).hexdigest()!=KINETICS_DIGESTS[profile]:
        raise ValueError('Reconstructed RNA kinetics model differs from its registered forecast')
    evidence = 'docs/FOXO3_SUPPRESSION_RESULTS.md' if 'training' in fit else 'docs/FLAT90_PRECURSOR_RESULTS.md'
    return model,dict(additional_rna_genes=sorted(TARGETS.keys()|fit['gains'].keys()),quarantined_rna={'CDH1':'FZR1/cadherin mismatch'},
                      kinetics_training_series=fit.get('training',['GSE24391','GSE282654']),
                      kinetics_parent_sha256=TRANSIENT_PARENT,kinetics_evidence=evidence,
                      effective_rna_turnover_multipliers=fit['rate_multipliers'])
