"""Balanced reference-RNA base incorporation, without RNA processing states.

One initiating NTP retains its 5-prime triphosphate; every subsequent NTP
addition releases one native PPi. This task adds resource stoichiometry to an
existing RNA birth event. Its token is not another biological RNA-state owner.
"""

from collections import Counter
from numbers import Integral
import re

import cobra


# Exact identities/protonation in the pinned Human2 and REGP networks. The
# caller selects an audited compartment explicitly; no new currency is added.
NTP_BINDINGS = {
    'A': ('MAM01371', 'ATP', 'C10H12N5O13P3', -4),
    'C': ('MAM01623', 'CTP', 'C9H12N3O14P3', -4),
    'G': ('MAM02034', 'GTP', 'C10H12N5O14P3', -4),
    'U': ('MAM03130', 'UTP', 'C9H11N2O15P3', -4),
}
PPI_BINDING = ('MAM02759', 'PPi', 'HO7P2', -3)


def build_rna_task(native, counts: dict, *, label: str, compartment: str):
    """Copy a network and add one uncapped 5-prime-PPP reference polymer task.

    Counts must already use A/C/G/U; DNA T is not silently converted. The
    bounded prototype accepts up to one million bases. Nuclear resources are
    appropriate for the declared PTEN reference task, while mapping its event
    to the source's cytoplasmic effective mRNA birth remains an assumption.
    Capping, polyadenylation, splicing, export, termination overhead, abortive
    products, nucleotide recycling and their costs/credits are absent.
    """
    if (not isinstance(label, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,40}', label)
            or compartment not in {'n', 'c'} or not isinstance(counts, dict) or not counts
            or any(base not in NTP_BINDINGS or not isinstance(number, Integral)
                   or isinstance(number, bool) or number < 0 for base, number in counts.items())):
        raise ValueError('Explicit compartment, label and integer A/C/G/U counts are required')
    counts = {base: int(number) for base, number in counts.items() if number}
    length = sum(counts.values())
    if not 1 <= length <= 1_000_000:
        raise ValueError('A positive reference RNA of at most one million bases is required')
    model = native.copy()

    def currency(binding):
        base_id, name, formula, charge = binding
        identifier = base_id+compartment
        if identifier not in model.metabolites:
            raise ValueError('Native RNA currency is missing: '+identifier)
        metabolite = model.metabolites.get_by_id(identifier)
        if (metabolite.compartment != compartment or metabolite.formula != formula
                or metabolite.charge != charge
                or (metabolite.name and metabolite.name.casefold() != name.casefold())):
            raise ValueError('Native RNA currency chemistry differs: '+identifier)
        return metabolite

    # Check all four identities even when a particular reference omits a base.
    ntps = {base: currency(binding) for base, binding in NTP_BINDINGS.items()}
    ppi = currency(PPI_BINDING)
    formula, charge, stoichiometry = Counter(), 0, {}
    for base, number in counts.items():
        ntp = ntps[base]
        formula.update({atom: number*int(value) for atom, value in ntp.elements.items()})
        charge += number*int(ntp.charge)
        stoichiometry[ntp] = -number
    bonds = length-1
    for atom, number in ppi.elements.items():
        formula[atom] -= bonds*int(number)
    charge -= bonds*int(ppi.charge)
    if charge != -length-3 or any(number < 0 for number in formula.values()):
        raise ValueError('Impossible reference 5-prime-triphosphate RNA chemistry')
    formula_text = ''.join(atom+(str(formula[atom]) if formula[atom] != 1 else '')
                           for atom in ['C', 'H', 'N', 'O', 'P'] if formula[atom])
    polymer_id = f'VHC_{label}_RNA5PPP_{compartment}'
    reaction_id, port_id = f'VHC_{label}_RNApolymerization', f'VHC_{label}_RNAdelivery'
    if polymer_id in model.metabolites or reaction_id in model.reactions or port_id in model.reactions:
        raise ValueError('A reference RNA task identifier already exists')
    changes = []
    for identifier in ['MAR13082', 'MAR10062']:
        if identifier not in model.reactions:
            raise ValueError('The audited conditional background is missing: '+identifier)
        reaction = model.reactions.get_by_id(identifier)
        changes.append({'reaction': identifier, 'old_bounds': list(reaction.bounds), 'new_bounds': [0, 0]})
        reaction.bounds = (0, 0)
    polymer = cobra.Metabolite(polymer_id, formula=formula_text, charge=charge, compartment=compartment)
    stoichiometry[polymer] = 1
    if bonds:
        stoichiometry[ppi] = bonds
    reaction = cobra.Reaction(reaction_id, lower_bound=0, upper_bound=1000)
    reaction.add_metabolites(stoichiometry)
    imbalance = reaction.check_mass_balance()
    if imbalance:
        raise ValueError('Reference RNA polymerization does not balance: '+str(imbalance))
    delivery = cobra.Reaction(port_id, lower_bound=0, upper_bound=1000)
    delivery.add_metabolites({polymer: -1})
    model.add_reactions([reaction, delivery])
    return model, {
        'chemistry_version': 'uncapped_RNA5PPP_native_NTP4_PPi3_v1',
        'label': label, 'compartment': compartment, 'bases': length, 'counts': counts,
        'polymer_metabolite': polymer_id, 'polymerization_reaction': reaction_id,
        'delivery_reaction': port_id, 'formal_formula': formula_text, 'formal_charge': charge,
        'ntp_molecules_per_reference_transcript': length,
        'ppi_molecules_per_reference_transcript': bonds,
        'polymerization_stoichiometry': {metabolite.id: value for metabolite, value in reaction.metabolites.items()},
        'mass_charge_imbalance': imbalance, 'disabled_background': changes,
        'cost_scope': 'Templated reference-base incorporation with initiating5primePPP; no extra hydrolysis, processing cost or recycling credit.',
        'ownership': 'Accounting token/drain only; native signaling retains its effective RNA-state birth/death ownership.',
    }
