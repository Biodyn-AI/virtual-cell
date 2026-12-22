"""Append up to 162 conditional reference tasks, preserving the old 80 namespace.

Only manufactured construction is tested here. The caller authenticates the
native context and exact old80 reference prefix; labels do not establish source
isoform, shared-stock function or activity ownership. No optimizer is called.
"""

from vhcell import task_assembly_v2 as legacy
from vhcell.biosynthesis import build_protein_task
from vhcell.rna_biosynthesis import build_rna_task


MAXIMUM_REFERENCES = 162
LEGACY_PREFIX = 80


def _derive_payload(template, reference, index):
    # Keep every old payload/audit bit governed by the frozen implementation.
    if index < LEGACY_PREFIX:
        return legacy._derive_payload(template, reference, index)
    label = "CYTO162_" + str(index)
    if reference["kind"] == "RNA":
        derived, audit = build_rna_task(template, reference["counts"], label=label, compartment="n")
        audit = {"translation_reaction": audit["polymerization_reaction"], **audit}
    else:
        derived, audit = build_protein_task(template, reference["counts"], label=label)
    tokens = [m for m in derived.metabolites if m.id not in template.metabolites]
    reactions = [r for r in derived.reactions if r.id not in template.reactions]
    if (len(tokens) != 1 or len(reactions) != 2
            or [r.id for r in reactions] != [audit["translation_reaction"], audit["delivery_reaction"]]):
        raise ValueError("Unchanged builder must add one token and two ordered reactions")
    return {"token": legacy._metabolite_record(tokens[0]),
        "reactions": [legacy._reaction_record(r) for r in reactions],
        "audit": {"event": reference["event"], **audit}}


def assemble_reference_tasks(native, references):
    """Return the same owned native with unchanged body chemistry appended.

    Indices0..79 retain CYTO80_i; indices80..161 use CYTO162_i. The template
    contains only required existing currencies and the two background IDs,
    never accumulated accounting tasks. Every body/chemistry/collision check
    completes before changing native bounds or adding any object. Existing
    fixed-template helper copies remain small; the full native is never copied.
    """
    references = list(references)
    if len(references) > MAXIMUM_REFERENCES:
        raise ValueError("At most 162 registered references required")
    if not references:
        return native, []
    if len({r.get("event") for r in references if isinstance(r, dict)}) != len(references):
        raise ValueError("One distinct event label per reference required")
    template = legacy._chemistry_template(native, references)
    payloads, new_metabolites, new_reactions = [], set(), set()
    for index, reference in enumerate(references):
        payload = _derive_payload(template, reference, index)
        token_id = payload["token"]["id"]
        reaction_ids = [record["id"] for record in payload["reactions"]]
        if (token_id in native.metabolites or token_id in new_metabolites
                or any(identifier in native.reactions or identifier in new_reactions for identifier in reaction_ids)):
            raise ValueError("A native task/token/drain identifier already exists")
        new_metabolites.add(token_id)
        new_reactions.update(reaction_ids)
        payloads.append(payload)
        # Preserve the naive audit history: task0 sees original background
        # bounds, later tasks see0,0, without growing the template itself.
        for identifier in legacy.BACKGROUND_IDS:
            template.reactions.get_by_id(identifier).bounds = (0, 0)
    for identifier in legacy.BACKGROUND_IDS:
        native.reactions.get_by_id(identifier).bounds = (0, 0)
    for payload in payloads:
        native.add_reactions(legacy._fresh_reactions(native, payload))
    return native, [payload["audit"] for payload in payloads]
