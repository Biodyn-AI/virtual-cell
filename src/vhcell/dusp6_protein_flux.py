"""Conditional basal-stock sensitivity for the three modeled forms of DUSP6."""
import math


def balanced_multipliers(birth, free_loss, bound_loss):
    """Two alternative rate changes that give zero instantaneous total-protein drift."""
    if not all(math.isfinite(x) for x in (birth, free_loss, bound_loss)):
        raise ValueError('Invalid basal rates')
    if min(birth, free_loss) <= 0 or not 0 <= bound_loss < birth:
        raise ValueError('Positive translation and free degradation cannot balance these losses')
    return (free_loss+bound_loss)/birth, (birth-bound_loss)/free_loss


def protein_variant(sbml, mode, comparison):
    """Assign the whole measured peptide group to the modeled protein as a sensitivity case."""
    import libsbml
    import roadrunner
    forms = ('MKP3','pERK_MKP3','ppERK_MKP3')
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if any(model.getSpecies(n).getCompartment() != 'Cytoplasm' for n in forms):
        raise ValueError('DUSP6 concentrations require a shared volume')
    # Only these four *amount* fluxes change the summed protein count.
    # Complex formation and dissociation cancel in this sum.
    net = {}
    for reaction in model.getListOfReactions():
        total = sum(sign*p.getStoichiometry() for sign, refs in (
                    (-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts()))
                    for p in refs if p.getSpecies() in forms)
        if total:
            net[reaction.getId()] = total
    if net != {'vTL92':1., 'vTLCd78':-1., 'vPd76':-1., 'vPd77':-1.}:
        raise ValueError('DUSP6 pool boundary changed')
    copies, volume, avogadro = (float(comparison[n]) for n in ('observed_copies_per_cell',
                               'model_reference_volume_L','model_Avogadro_per_mol'))
    if volume != model.getCompartment('Cytoplasm').getSize():
        raise ValueError('Protein assay reference volume mismatch')
    free = copies/(avogadro*volume*1e-9)-sum(model.getSpecies(n).getInitialConcentration() for n in forms[1:])
    if free <= 0:
        raise ValueError('Proposed protein stock already exceeded by bound forms')
    model.getSpecies('MKP3').setInitialConcentration(free)
    working = roadrunner.RoadRunner(libsbml.writeSBMLToString(document))
    rates = {name:float(working[name]) for name in net}
    high, slow = balanced_multipliers(rates['vTL92'], rates['vTLCd78'], rates['vPd76']+rates['vPd77'])
    name, factor = {'high_translation':('vTL92',high), 'slow_degradation':('vTLCd78',slow)}[mode]
    law = model.getReaction(name).getKineticLaw()
    original = libsbml.formulaToL3String(law.getMath())
    law.setMath(libsbml.parseL3Formula(f'{factor!r}*({original})'))
    variant = libsbml.writeSBMLToString(document)
    # Check the proposed balance in the actual SBML executable with its native
    # compartment factors. This condition refers only to the initial instant.
    rr = roadrunner.RoadRunner(variant)
    adjusted = {n:float(rr[n]) for n in net}
    if abs(sum(net[n]*v for n,v in adjusted.items())) > 1e-11*adjusted['vTL92']:
        raise ValueError('Revised executable protein rates fail initial balance')
    return variant, dict(mode=mode, scaled_reaction=name, multiplier=factor,
                        starting_copies=copies, original_rates_nmol_s=rates,
                        revised_rates_nmol_s=adjusted, translation_scale=(factor if name=='vTL92' else 1.))
