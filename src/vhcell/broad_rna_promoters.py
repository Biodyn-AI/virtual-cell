"""Rest-preserving calibration of native regulatory strength in the MCF10A EGF panel."""
from hashlib import sha256
from math import isfinite


SELECTED_SHA256 = 'b4a85772d72180a4caf36ab51e6f798c11c9faa7c037d57d36d11c51c9625cef'
# These are the nonzero native FOXOnuc transcription reactions; ERBB4 has
# neither basal nor inducible transcription and has no baseline-relative RNA.
FOXO_GENES = {'BCL2L11':55, 'EGFR':58, 'ERBB2':59, 'ERBB3':60, 'MET':63,
              'PDGFRA':65, 'PDGFRB':66, 'FGFR1':127, 'FGFR2':128, 'IGF1R':136, 'INSR':140}
ATTENUATED_GENES = {'SPRY2':68, 'DUSP1':97, 'JUN':99}
PANEL = ('CCND1','CCND2','CCND3','CDKN1A','BBC3','PMAIP1', *FOXO_GENES, *ATTENUATED_GENES)


def rest_preserving_rates(basal, inducible, occupancy, mode, factor):
    """Repartition the same resting transcription while keeping the native Hill shape."""
    if (not all(isfinite(v) for v in (basal, inducible, occupancy, factor)) or basal <= 0
            or inducible <= 0 or not 0 < occupancy <= 1 or mode not in ('foxo','attenuation')
            or (mode=='foxo' and factor < 1) or (mode=='attenuation' and not 0 <= factor <= 1)):
        raise ValueError('Invalid resting basal, occupancy, capacity or regulatory strength')
    if factor == 1:
        return basal, inducible
    rest = basal + inducible*occupancy
    if mode == 'foxo':
        divisor = basal + factor*inducible*occupancy
        return basal*rest/divisor, factor*inducible*rest/divisor
    return basal + (1-factor)*inducible*occupancy, factor*inducible


def build_broad_rna_sbml(source, foxo_odds, inducible_fraction):
    """Return the closed-loop SBML variant and the resting rate audit for its 14 genes."""
    import libsbml
    if sha256(source.encode()).hexdigest() != SELECTED_SHA256:
        raise ValueError('Expected the locked DUSP6/MYC profile with native FOS')
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    edits = {}
    for gene, number in {**FOXO_GENES, **ATTENUATED_GENES}.items():
        prefix = f'k{2720+number}_'
        reaction = model.getReaction(f'vTC{number}')
        drivers = [m.getSpecies() for m in reaction.getListOfModifiers() if m.getSpecies()!=f'ag_{gene}']
        expected = ['FOXOnuc'] if gene in FOXO_GENES else (['pcFos_cJun'] if gene=='JUN' else ['ppERKnuc','pRSKnuc'])
        if drivers!=expected or reaction.getProduct(0).getSpecies()!=f'm_{gene}':
            raise ValueError('Unexpected source promoter wiring for '+gene)
        # Native ERK/RSK occupancy sums the two input powers before saturation.
        power_sum = 0.
        for index, driver in enumerate(drivers):
            resting = model.getSpecies(driver).getInitialConcentration()
            half = model.getParameter(prefix+str(3+2*index)).getValue()
            exponent = model.getParameter(prefix+str(4+2*index)).getValue()
            power_sum += (resting/half)**exponent
        occupancy = power_sum/(1+power_sum)
        ids = [prefix+'1',prefix+'2']
        previous = [model.getParameter(n).getValue() for n in ids]
        mode, factor = ('foxo', foxo_odds) if gene in FOXO_GENES else ('attenuation', inducible_fraction)
        revised = rest_preserving_rates(*previous, occupancy, mode, factor)
        for symbol, coefficient in zip(ids, revised):
            if model.getParameter(symbol).setValue(coefficient) != libsbml.LIBSBML_OPERATION_SUCCESS:
                raise ValueError('Cannot update '+symbol)
        edits[gene] = dict(drivers=drivers, resting_H=occupancy, parameter_ids=ids,
                           original=previous, revised=list(revised))
    return (source if (foxo_odds,inducible_fraction)==(1,1) else libsbml.writeSBMLToString(document)), edits
