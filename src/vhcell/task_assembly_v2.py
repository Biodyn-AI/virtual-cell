"""Assemble unchanged reference chemistry without repeatedly copying a GEM.

The small template is a builder input, never a metabolic network or LP witness.
Only the old builders' newly created token and two reactions leave it. The
caller owns the native model and receives that same object with tasks appended.
"""
from copy import deepcopy

import cobra

from vhcell.biosynthesis import AA_BINDINGS, CURRENCIES, build_protein_task
from vhcell.rna_biosynthesis import NTP_BINDINGS, PPI_BINDING, build_rna_task

BACKGROUND_IDS = ('MAR13082', 'MAR10062')
MAXIMUM_REFERENCES = 80


def _metabolite_record(metabolite):
    return {'id': metabolite.id, 'name': metabolite.name,
        'formula': metabolite.formula, 'charge': metabolite.charge,
        'compartment': metabolite.compartment,
        'notes': deepcopy(metabolite.notes), 'annotation': deepcopy(metabolite.annotation)}


def _new_metabolite(record):
    # Construct a fresh object; copying a parented Cobra object can follow its
    # model/solver references. These are precisely the attributes the unchanged
    # builders use and the metadata their newly created tokens expose.
    metabolite = cobra.Metabolite(record['id'], name=record['name'],
        formula=record['formula'], charge=record['charge'], compartment=record['compartment'])
    metabolite.notes = deepcopy(record['notes'])
    metabolite.annotation = deepcopy(record['annotation'])
    return metabolite


def _chemistry_template(native, references):
    required = set()
    for reference in references:
        if (not isinstance(reference, dict) or reference.get('kind') not in ('RNA', 'protein')
                or not isinstance(reference.get('counts'), dict) or not reference.get('event')):
            raise ValueError('Named RNA/protein references with explicit counts required')
        if reference['kind'] == 'RNA':
            required.update(binding[0]+'n' for binding in NTP_BINDINGS.values())
            required.add(PPI_BINDING[0]+'n')
        else:
            required.update(binding[0] for binding in CURRENCIES.values())
            for amino_acid, number in reference['counts'].items():
                if amino_acid not in AA_BINDINGS:
                    raise ValueError('Unknown reference amino acid')
                # A zero count is removed by the old builder and imposes no
                # otherwise-unused native tRNA requirement. Its full type and
                # range validation remains the old builder's responsibility.
                if number != 0:
                    required.update(AA_BINDINGS[amino_acid][:3])
    if any(identifier not in native.reactions for identifier in BACKGROUND_IDS):
        raise ValueError('Both unchanged native background reactions required')
    if any(identifier not in native.metabolites for identifier in required):
        raise ValueError('Native reference chemistry metabolite missing')
    template = cobra.Model('reference_chemistry_template_v2')
    # Retain source order and attributes. No formula, charge, compartment or
    # human-network currency is inferred or repaired here.
    template.add_metabolites([_new_metabolite(_metabolite_record(m))
        for m in native.metabolites if m.id in required])
    for identifier in BACKGROUND_IDS:
        source = native.reactions.get_by_id(identifier)
        template.add_reactions([cobra.Reaction(identifier, name=source.name,
            lower_bound=source.lower_bound, upper_bound=source.upper_bound)])
    # The two empty template reactions carry only the IDs/bounds read by the
    # old helpers' background audit. Their stoichiometry is never exported.
    return template


def _reaction_record(reaction):
    return {'id': reaction.id, 'name': reaction.name,
        'bounds': tuple(reaction.bounds), 'gene_reaction_rule': reaction.gene_reaction_rule,
        'subsystem': reaction.subsystem, 'notes': deepcopy(reaction.notes),
        'annotation': deepcopy(reaction.annotation),
        'stoichiometry': [(m.id, coefficient) for m, coefficient in reaction.metabolites.items()]}


def _derive_payload(template, reference, index):
    label = 'CYTO80_'+str(index)
    if reference['kind'] == 'RNA':
        derived, audit = build_rna_task(template, reference['counts'], label=label, compartment='n')
        audit = {'translation_reaction': audit['polymerization_reaction'], **audit}
    else:
        derived, audit = build_protein_task(template, reference['counts'], label=label)
    tokens = [m for m in derived.metabolites if m.id not in template.metabolites]
    reactions = [r for r in derived.reactions if r.id not in template.reactions]
    if (len(tokens) != 1 or len(reactions) != 2
            or [r.id for r in reactions] != [audit['translation_reaction'], audit['delivery_reaction']]):
        raise ValueError('Unchanged builder must add exactly one token and two ordered reactions')
    return {'token': _metabolite_record(tokens[0]),
        'reactions': [_reaction_record(r) for r in reactions],
        'audit': {'event': reference['event'], **audit}}


def _fresh_reactions(native, payload):
    token = _new_metabolite(payload['token'])
    reactions = []
    for record in payload['reactions']:
        reaction = cobra.Reaction(record['id'], name=record['name'],
            lower_bound=record['bounds'][0], upper_bound=record['bounds'][1])
        reaction.gene_reaction_rule = record['gene_reaction_rule']
        reaction.subsystem = record['subsystem']
        reaction.notes = deepcopy(record['notes'])
        reaction.annotation = deepcopy(record['annotation'])
        reaction.add_metabolites({(token if identifier == token.id else native.metabolites.get_by_id(identifier)): value
            for identifier, value in record['stoichiometry']})
        reactions.append(reaction)
    return reactions


def assemble_reference_tasks(native, references):
    """Append at most eighty unchanged body tasks to the same owned native.

    All chemistry and collision validation precedes mutation of the native
    model. No optimizer, native Model.copy, solver-state transfer, monkeypatch
    or manual C allocation cleanup is used. The old helpers still copy their
    fixed small template; it never accumulates earlier task tokens/reactions.
    """
    references = list(references)
    if len(references) > MAXIMUM_REFERENCES:
        raise ValueError('At most eighty registered references required')
    if not references:
        return native, []
    if len({r.get('event') for r in references if isinstance(r, dict)}) != len(references):
        raise ValueError('One distinct event label per reference required')
    template = _chemistry_template(native, references)
    payloads = []
    new_metabolites, new_reactions = set(), set()
    for index, reference in enumerate(references):
        payload = _derive_payload(template, reference, index)
        token_id = payload['token']['id']
        reaction_ids = [record['id'] for record in payload['reactions']]
        if (token_id in native.metabolites or token_id in new_metabolites
                or any(identifier in native.reactions or identifier in new_reactions for identifier in reaction_ids)):
            raise ValueError('A native task/token/drain identifier already exists')
        new_metabolites.add(token_id)
        new_reactions.update(reaction_ids)
        payloads.append(payload)
        # The naive sequential builder sees original bounds only on its first
        # task. Later audits see [0,0], even though this template does not grow.
        for identifier in BACKGROUND_IDS:
            template.reactions.get_by_id(identifier).bounds = (0, 0)
    for identifier in BACKGROUND_IDS:
        native.reactions.get_by_id(identifier).bounds = (0, 0)
    for payload in payloads:
        # Fresh objects refer to the existing native metabolites by exact ID;
        # the only new metabolite is the builder-generated accounting token.
        native.add_reactions(_fresh_reactions(native, payload))
    return native, [payload['audit'] for payload in payloads]
