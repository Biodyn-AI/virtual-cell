"""Static exact-literal promoter/RNA proofs; no rate or trajectory evaluator."""
from collections import defaultdict
from fractions import Fraction
import hashlib
import xml.etree.ElementTree as ET


def _tag(node):
    return node.tag.rsplit('}', 1)[-1]


def _child(node, name):
    return next((entry for entry in node if _tag(entry) == name), None)


def _indexed(nodes):
    if nodes is None:
        raise ValueError('Explicit source collection required')
    indexed = {node.get('id'): node for node in nodes}
    if None in indexed or len(indexed) != len(nodes):
        raise ValueError('Unique explicit source identifiers required')
    return indexed


def _number(text):
    try:
        return Fraction(text)
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise ValueError('Finite exact numeric literal required') from error


def _tree(node):
    """Keep literal structure and normalize numeric literals, without evaluation."""
    if node is None:
        raise ValueError('Explicit MathML required')
    kind = _tag(node)
    if kind == 'math' and len(node) == 1:
        return _tree(node[0])
    if kind == 'ci' and not len(node):
        return ('ci', (node.text or '').strip())
    if kind == 'cn':
        text = (node.text or '').strip()
        if len(node):
            if len(node) != 1 or _tag(node[0]) != 'sep' or node.get('type') != 'e-notation':
                raise ValueError('Ordinary numeric literal required')
            text += 'e'+(node[0].tail or '').strip()
        return ('cn', str(_number(text)))
    if kind == 'apply' and len(node) > 1 and _tag(node[0]) in ('times', 'plus', 'minus', 'divide', 'power'):
        return (_tag(node[0]), *(_tree(entry) for entry in list(node)[1:]))
    raise ValueError('Unsupported relevant source arithmetic')


def _names(expression):
    if expression[0] == 'ci':
        return {expression[1]}
    if expression[0] == 'cn':
        return set()
    return set().union(*(_names(entry) for entry in expression[1:]))


def _zero(expression, fixed_values, zero_symbols=()):
    """Boolean zero certificate, conditional on the whole expression's domain.

    This propagates only literal/fixed zeros through products, sums and a
    numerator. It never calculates a kinetic law at a state or simplifies a
    singular denominator into a valid value.
    """
    kind = expression[0]
    if kind == 'ci':
        return expression[1] in zero_symbols or fixed_values.get(expression[1]) == 0
    if kind == 'cn':
        return _number(expression[1]) == 0
    if kind == 'times':
        return any(_zero(entry, fixed_values, zero_symbols) for entry in expression[1:])
    if kind in ('plus', 'minus'):
        return all(_zero(entry, fixed_values, zero_symbols) for entry in expression[1:])
    if kind == 'divide':
        return _zero(expression[1], fixed_values, zero_symbols)
    return False


def _reject_zero_denominator(expression, fixed_values, zero_symbols=()):
    if expression[0] in ('ci', 'cn'):
        return
    if expression[0] == 'divide' and _zero(expression[2], fixed_values, zero_symbols):
        raise ValueError('A zero factor cannot hide an identically zero denominator')
    for entry in expression[1:]:
        _reject_zero_denominator(entry, fixed_values, zero_symbols)


def _references(reaction, field):
    output = {}
    for reference in _child(reaction, field) or []:
        if reference.get('constant') != 'true' or len(reference):
            raise ValueError('Fixed ordinary source stoichiometry required')
        identifier = reference.get('species')
        output[identifier] = output.get(identifier, Fraction(0))+_number(reference.get('stoichiometry', '1'))
    return output


def analyze_source(xml, ordered_genes):
    """Return source-bound proofs under exact decimal-literal interpretation.

    Production source identity/counts are separately fixed by the audit driver.
    Small synthetic sources use the same checks. No model variant is generated.
    """
    payload = xml.encode('utf-8') if isinstance(xml, str) else bytes(xml)
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        raise ValueError('Readable source XML required') from error
    model = _child(root, 'model')
    if (model is None or model.get('timeUnits') != 'second' or model.get('volumeUnits') != 'litre'
            or model.get('conversionFactor') is not None
            or any(len(_child(model, name) or []) for name in ('listOfRules', 'listOfEvents',
                'listOfInitialAssignments', 'listOfFunctionDefinitions'))):
        raise ValueError('Source clock and absence of hidden assignments/conversions required')
    species = _indexed(_child(model, 'listOfSpecies'))
    parameters = _indexed(_child(model, 'listOfParameters'))
    compartments = _indexed(_child(model, 'listOfCompartments'))
    reactions = _indexed(_child(model, 'listOfReactions'))
    if any(entry.get('conversionFactor') is not None for entry in species.values()):
        raise ValueError('No species conversion factors permitted')
    if (set(species) & (set(parameters) | set(compartments)) or set(parameters) & set(compartments)):
        raise ValueError('Unambiguous source symbols required')
    fixed = {}
    for identifier, parameter in parameters.items():
        if parameter.get('constant', 'true') != 'true':
            raise ValueError('Fixed source parameters required')
        fixed[identifier] = _number(parameter.get('value'))
    volumes = {}
    for identifier, compartment in compartments.items():
        volume = _number(compartment.get('size'))
        if compartment.get('constant') != 'true' or compartment.get('units') != 'litre' or volume <= 0:
            raise ValueError('Positive fixed source litre volumes required')
        volumes[identifier] = volume
    genes = list(ordered_genes)
    if not genes or len(set(genes)) != len(genes):
        raise ValueError('Ordered distinct source gene labels required')
    reads = defaultdict(set); writes = defaultdict(dict); participants = defaultdict(set)
    for identifier, reaction in reactions.items():
        law = _child(reaction, 'kineticLaw')
        if law is None or _child(law, 'math') is None:
            raise ValueError('Explicit source kinetic laws required')
        if any(len(_child(law, name) or []) for name in ('listOfLocalParameters', 'listOfParameters')):
            raise ValueError('No local parameter shadows permitted')
        for node in _child(law, 'math').iter():
            if _tag(node) == 'ci':
                reads[(node.text or '').strip()].add(identifier)
        for field, sign in [('listOfReactants', -1), ('listOfProducts', 1)]:
            for name, coefficient in _references(reaction, field).items():
                participants[name].add(identifier)
                writes[name][identifier] = writes[name].get(identifier, Fraction(0))+sign*coefficient
    known = set(species) | set(fixed) | set(volumes)
    def expression(identifier):
        node = _tree(_child(_child(reactions[identifier], 'kineticLaw'), 'math'))
        if not _names(node) <= known:
            raise ValueError('Undeclared symbol in relevant source law')
        _reject_zero_denominator(node, fixed)
        return node
    def dynamic_concentration(identifier):
        node = species[identifier]
        if (node.get('constant') != 'false' or node.get('boundaryCondition') != 'false'
                or node.get('hasOnlySubstanceUnits') != 'false' or node.get('initialAmount') is not None
                or node.get('compartment') not in volumes):
            raise ValueError('Ordinary dynamic concentration in a fixed volume required')
        initial = _number(node.get('initialConcentration'))
        if initial < 0:
            raise ValueError('Nonnegative source initializer required')
        return initial, node.get('compartment')
    def factor(identifier, state):
        node = expression(identifier)
        if (len(node) != 3 or node[0] != 'times' or node[1][0] != 'ci'
                or node[1][1] not in fixed or node[2] != ('ci', state)):
            raise ValueError('Literal fixed coefficient times promoter state required')
        parameter = node[1][1]
        if fixed[parameter] <= 0:
            raise ValueError('Positive fixed promoter coefficient required')
        return parameter
    def transition(identifier, reactant, product):
        reaction = reactions[identifier]
        if (reaction.get('reversible') != 'false'
                or _references(reaction, 'listOfReactants') != {reactant: Fraction(1)}
                or _references(reaction, 'listOfProducts') != {product: Fraction(1)}):
            raise ValueError('Only the two exact irreversible promoter transfers permitted')
    promoter_rows = []; patterns = []; clocks = []; zero_rows = []; obstructions = []
    zero_transcription = []; nonzero_flows = 0; promoter_ids = set(); zero_translation = 0
    for index, gene in enumerate(genes, 1):
        active, inactive, rna = 'ag_'+gene, 'ig_'+gene, 'm_'+gene
        gac, gin, tc, decay = ('vGac'+str(index), 'vGin'+str(index), 'vTC'+str(index), 'vTCd'+str(index))
        if _references(reactions[tc], 'listOfProducts') != {rna: Fraction(1)} or _references(reactions[tc], 'listOfReactants'):
            raise ValueError('Source gene order and one-RNA birth direction required')
        a0, compartment = dynamic_concentration(active); i0, other_compartment = dynamic_concentration(inactive)
        if compartment != other_compartment:
            raise ValueError('One common promoter concentration compartment required')
        transition(gac, inactive, active); transition(gin, active, inactive)
        on, off = factor(gac, inactive), factor(gin, active)
        for identifier, expected in [(active, {gac: Fraction(1), gin: Fraction(-1)}),
                (inactive, {gac: Fraction(-1), gin: Fraction(1)})]:
            if ({key: value for key, value in writes[identifier].items() if value} != expected
                    or participants[identifier] != {gac, gin}):
                raise ValueError('No additional promoter writers or stoichiometric participants permitted')
        if reads[active] != {tc, gin} or reads[inactive] != {gac}:
            raise ValueError('Promoters may only enter their transfers and own transcription law')
        gross = fixed[on]*i0
        if gross != fixed[off]*a0:
            raise ValueError('Published decimal promoter initializer is not exactly stationary')
        nonzero_flows += gross > 0
        pattern = [species[active].get('initialConcentration'), species[inactive].get('initialConcentration'),
            str(a0), str(i0), str(gross), str(a0+i0)]
        if pattern not in patterns:
            patterns.append(pattern)
        clock = [compartment, str(fixed[on]), str(fixed[off]), str((fixed[on]+fixed[off])/volumes[compartment])]
        if clock not in clocks:
            clocks.append(clock)
        promoter_rows.append([index, gene, compartment, patterns.index(pattern), on, off, clocks.index(clock)])
        promoter_ids.update([active, inactive])
        rna0, rna_compartment = dynamic_concentration(rna)
        if {key: value for key, value in writes[rna].items() if value} != {tc: Fraction(1), decay: Fraction(-1)}:
            raise ValueError('Only transcription and linear decay may write each RNA')
        decay_node = expression(decay)
        if (len(decay_node) != 4 or decay_node[0] != 'times' or decay_node[1][0] != 'ci'
                or decay_node[1][1] not in fixed or decay_node[2:] != (('ci', rna), ('ci', rna_compartment))):
            raise ValueError('Same-compartment fixed linear RNA decay required')
        decay_parameter = decay_node[1][1]
        if fixed[decay_parameter] < 0:
            raise ValueError('Nonnegative RNA decay coefficient required')
        transcription = expression(tc)
        tc_zero = _zero(transcription, fixed)
        if tc_zero:
            zero_transcription.append(index)
        if rna0 != 0:
            continue
        if not tc_zero:
            obstructions.append([index, gene, 'transcription_not_identically_zero'])
            continue
        tl = 'vTL'+str(index); product = None; tl_zero = False
        if tl in reactions:
            translation = expression(tl)
            _reject_zero_denominator(translation, fixed, {rna})
            tl_zero = _zero(translation, fixed, {rna})
            products = _references(reactions[tl], 'listOfProducts')
            if len(products) != 1 or next(iter(products.values())) != 1 or _references(reactions[tl], 'listOfReactants'):
                raise ValueError('Explicit gross one-product translation required')
            product = next(iter(products))
        zero_translation += tl_zero
        zero_coefficients = sorted(name for name in _names(transcription) if fixed.get(name) == 0)
        zero_rows.append([index, gene, decay_parameter, str(fixed[decay_parameter]), rna_compartment,
            product, zero_coefficients, tl_zero])
    return {'schema': 'source_invariant_registry_v1', 'passed': True,
        'source_sha256': hashlib.sha256(payload).hexdigest(),
        'counts': {'source_species': len(species), 'stationary_promoter_pairs': len(promoter_rows),
            'constant_promoter_coordinates': len(promoter_ids), 'nonzero_balanced_gross_flow_pairs': nonzero_flows,
            'zero_gross_flow_pairs': len(promoter_rows)-nonzero_flows,
            'zero_RNA_invariants': len(zero_rows), 'zero_birth_columns': len(zero_transcription)+zero_translation},
        'promoter_columns': ['index', 'gene', 'compartment', 'initial_pattern', 'kon_parameter', 'koff_parameter', 'clock'],
        'promoter_rows': promoter_rows,
        'initial_pattern_columns': ['active_literal', 'inactive_literal', 'active_fraction', 'inactive_fraction', 'balanced_gross_extent', 'total_concentration'],
        'initial_patterns': patterns,
        'fast_clock_columns': ['compartment', 'kon_fraction', 'koff_fraction', 'decay_magnitude_per_source_second'],
        'fast_clocks': clocks,
        'zero_RNA_columns': ['index', 'gene', 'decay_parameter', 'decay_fraction', 'compartment', 'translation_product',
            'TC_fixed_zero_parameters', 'translation_zero_on_regular_domain'],
        'zero_RNA_rows': zero_rows, 'zero_transcription_indices': zero_transcription,
        'zero_initial_RNA_obstructions': obstructions,
        'species_ID_templates': {'active': 'ag_{gene}', 'inactive': 'ig_{gene}', 'RNA': 'm_{gene}'},
        'reaction_ID_templates': {'activation': 'vGac{index}', 'inactivation': 'vGin{index}',
            'transcription': 'vTC{index}', 'RNA_decay': 'vTCd{index}', 'translation': 'vTL{index}'},
        'potential_native_coordinates_after_promoter_elimination': len(species)-len(promoter_ids),
        'potential_native_coordinates_after_additional_zero_RNAs': len(species)-len(promoter_ids)-len(zero_rows),
        'gross_transfer_fluxes_set_to_zero': False, 'binary64_path_equivalence_claimed': False,
        'full_network_existence_uniqueness_or_positivity_proved': False,
        'physical_clock_or_gene_inventory_repaired': False, 'variant_generated': False,
        'proof_assumptions': [
            'Exact rational interpretation of published decimal initializers and fixed coefficients; unchanged controls.',
            'Regular classical trajectories where all literal expressions and denominators are defined; no global existence or positivity proof.',
            'Each isolated promoter obeys a_prime=(kon*i-koff*a)/V and i_prime=-a_prime. Exact stationary initial balance fixes both states; matched gross transfers remain, not zero fluxes.',
            'Zero RNA obeys m_prime=-kd*m with m0=0; kd=0 is a valid degenerate case. Protein/ligand/complex stocks are not set to zero.',
            'Binary64 parsing and C*V/V initialization can leave the exact literal manifold by an ULP. Constant reduction is not a bitwise reproduction claim; off-manifold initializers retain an analytic exponential transient.',
            'Potential coordinate counts describe a future separately reviewed reduction; accepted sources, trajectories, failed signed rates and current LP inputs remain unchanged.']}
