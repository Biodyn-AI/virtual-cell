"""Global currency boundary for protein phosphorylation-group bookkeeping.

The signed elemental difference below is a modification of an existing
protein. It is not a free chemical species or a new metabolic-network token.
No compartment, pH, ATP affinity or resource-feedback law is supplied here.
"""

import math
from numbers import Real

# Human2's declared ionization convention; independently checked against
# Rhea46608 (kinase transfer) and Rhea10684 (phosphatase hydrolysis).
CURRENCY_COMPOSITION = {
    'ATP': {'C':10,'H':12,'N':5,'O':13,'P':3,'charge':-4},
    'ADP': {'C':10,'H':12,'N':5,'O':10,'P':2,'charge':-3},
    'water': {'H':2,'O':1},
    'Pi_release_equivalent': {'H':1,'O':4,'P':1,'charge':-2},
    'proton': {'H':1,'charge':1},
}
PROTEIN_PHOSPHATE_DIFFERENCE = {'H':-1,'O':3,'P':1,'charge':-2}


def phosphorylation_currency_ledger(initial_bound_phosphate_mol,
        final_bound_phosphate_mol, additions_mol, dephosphorylations_mol,
        protein_losses_mol):
    """Map separate per-site counters to a balanced GLOBAL amount boundary.

    Kinase transfer uses ATP -> ADP + H+, retaining the group on protein.
    Hydrolysis uses water and releases a phosphate equivalent. Protein loss
    exports its modification group without a free-Pi recycling credit.
    Protein cores cancel from this difference calculation. This neither
    accounts for their synthesis/degradation chemistry nor writes any pool.
    The caller must establish one ATP per added group for its source events.
    """
    supplied = [initial_bound_phosphate_mol,final_bound_phosphate_mol,
                additions_mol,dephosphorylations_mol,protein_losses_mol]
    if any(isinstance(value,bool) or not isinstance(value,Real) for value in supplied):
        raise ValueError('Explicit finite nonnegative real molar amounts required')
    amounts = [float(value) for value in supplied]
    if (any(not math.isfinite(value) or value < 0 for value in amounts)
            or any(converted == 0 and original != 0 for original,converted in zip(supplied,amounts))):
        raise ValueError('Molar amounts must remain finite nonnegative and resolved after conversion')
    initial,final,addition,removal,loss = amounts
    change = math.fsum([final,-initial])
    inventory_error = math.fsum([final,-initial,-addition,removal,loss])
    tolerance = 1e-26+1e-8*max(initial,final,math.fsum([addition,removal,loss]))
    if abs(inventory_error) > tolerance:
        raise ValueError('The bound-phosphate inventory and separate event counters disagree')
    currency = {'ATP':-addition,'ADP':addition,'water':-removal,
                'Pi_release_equivalent':removal,'proton':addition}
    residual = {}
    for element in ['C','H','N','O','P','charge']:
        group = PROTEIN_PHOSPHATE_DIFFERENCE.get(element,0)
        residual[element] = math.fsum([
            *[amount*CURRENCY_COMPOSITION[name].get(element,0) for name,amount in currency.items()],
            group*change,group*loss])
    # An inventory error contributes g*error to the elemental residual;
    # the additional term allows ordinary floating summation of gross flows.
    gross_scale = math.fsum([initial,final,addition,removal,loss])
    if max(abs(value) for value in residual.values()) > 3*tolerance+1e-14*gross_scale:
        raise ValueError('The global currency/modification boundary does not balance')
    return {'currency_mol':currency,'bound_phosphate_change_mol':change,
            'phosphorylated_material_export_P_mol':loss,
            'inventory_error_mol':inventory_error,
            'element_and_charge_residual_mol':residual,
            'protein_modification_difference_vector':dict(PROTEIN_PHOSPHATE_DIFFERENCE),
            'difference_vector_is_a_physical_species':False,
            'free_Pi_state_written':False,'ATP_state_written':False,
            'compartment_assignment':None,
            'scope':'Global modification-dependent amount bookkeeping; no full protein chemistry, metabolic feasibility, physical pH or kinetic feedback claim.'}
