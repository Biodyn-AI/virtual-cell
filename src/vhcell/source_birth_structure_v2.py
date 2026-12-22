"""Narrow static birth-law binding; no rate, initializer or bound evaluator.

Only the three documented transcription templates are accepted. Numeric
literals are exact source decimals. Actual runtime coefficients, entry anchors
and trajectory-domain assumptions require separate caller evidence.
"""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import re
import xml.etree.ElementTree as ET

from vhcell.source_invariants import _tree, _names


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _tag(node):
    return node.tag.rsplit("}", 1)[-1]


def _child(node, name):
    found = [entry for entry in node if _tag(entry) == name]
    _need(len(found) <= 1, "One explicit source collection required")
    return found[0] if found else None


def _items(node, name):
    group = _child(node, name)
    return list(group) if group is not None else []


def _index(node, name):
    items = _items(node, name)
    result = {entry.get("id"): entry for entry in items}
    _need(items and len(result) == len(items) and all(result), "Unique nonempty source IDs required")
    return result


def _number(text):
    _need(isinstance(text, str) and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text.strip()),
          "Finite decimal source literal required")
    try:
        return Fraction(text)
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise ValueError("Finite exact source literal required") from error


def _sha(value):
    encoded = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    return hashlib.sha256(encoded).hexdigest()


def _ci(tree):
    _need(len(tree) == 2 and tree[0] == "ci" and tree[1], "One literal source symbol required")
    return tree[1]


def _references(reaction, side):
    result = {}
    for ref in _items(reaction, side):
        symbol = ref.get("species")
        _need(symbol and symbol not in result and not len(ref) and ref.get("constant", "true") == "true",
              "Unique ordinary selected stoichiometric references required")
        result[symbol] = _number(ref.get("stoichiometry", "1"))
    return result


def bind_birth_structure(xml_bytes, owners, expected_source_sha256):
    """Return structural facts for ordered explicit(index,gene,product) owners.

    Products may be shared; indices and gene labels must be unique. This proves
    only the source templates and coefficient interpretation, not actual
    initializer identity, nonnegative EIF4E, global flow or physical time.
    """
    if not isinstance(xml_bytes, bytes):
        raise TypeError("Exact XML bytes required")
    source_sha = hashlib.sha256(xml_bytes).hexdigest()
    _need(isinstance(expected_source_sha256, str) and re.fullmatch("[0-9a-f]{64}", expected_source_sha256)
          and source_sha == expected_source_sha256, "Authenticated exact source bytes required")
    owners = list(owners)
    _need(owners and all(isinstance(row, (list, tuple)) and len(row) == 3 for row in owners),
          "Explicit ordered source owner triples required")
    _need(all(type(i) is int and i > 0 and isinstance(g, str) and g and isinstance(p, str) and p
              for i, g, p in owners), "Positive source indices and nonempty identities required")
    _need(len({row[0] for row in owners}) == len({row[1] for row in owners}) == len(owners),
          "Distinct source indices and genes required")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as error:
        raise ValueError("Readable source XML required") from error
    model = _child(root, "model")
    _need(model is not None and model.get("timeUnits") == "second" and model.get("volumeUnits") == "litre"
          and model.get("conversionFactor") is None, "Declared source clock/volume without conversion factor required")
    _need(not any(_items(model, group) for group in ("listOfRules", "listOfEvents", "listOfInitialAssignments",
                                                   "listOfFunctionDefinitions")), "Hidden assignment/function semantics unsupported")
    species = _index(model, "listOfSpecies")
    parameters = _index(model, "listOfParameters")
    volumes = _index(model, "listOfCompartments")
    reactions = _index(model, "listOfReactions")
    collections = [set(species), set(parameters), set(volumes), set(reactions)]
    _need(sum(map(len, collections)) == len(set().union(*collections)), "Unambiguous global source IDs required")
    _need(all(node.get("conversionFactor") is None for node in species.values()), "Species conversions unsupported")
    known = set(species) | set(parameters) | set(volumes)

    def parameter(symbol, positive=False):
        _need(symbol in parameters, "Selected fixed parameter required")
        node = parameters[symbol]
        _need(node.get("constant") == "true", "Selected parameters must be explicitly constant")
        literal = node.get("value"); value = _number(literal)
        _need(value > 0 if positive else value >= 0, "Positive denominator or nonnegative coefficient required")
        return {"id": symbol, "literal": literal, "fraction": str(value)}

    def volume(symbol):
        _need(symbol in volumes, "Declared source volume required")
        node = volumes[symbol]; literal = node.get("size")
        _need(node.get("constant") == "true" and node.get("units") == "litre" and _number(literal) > 0,
              "Positive fixed litre volume required")
        return {"id": symbol, "literal": literal, "fraction": str(_number(literal))}

    def dynamic(symbol, compartment=None):
        _need(symbol in species, "Declared selected species required")
        node = species[symbol]; location = node.get("compartment")
        _need(all(node.get(flag, "false") == "false" for flag in
                  ("constant", "boundaryCondition", "hasOnlySubstanceUnits")) and node.get("initialAmount") is None,
              "Ordinary dynamic concentration species required")
        volume(location)
        _need(compartment is None or location == compartment, "Selected source compartments must match")
        # Published initialConcentration is deliberately not an actual-entry
        # anchor. The later caller must authenticate its effective initializer.

    def expression(identifier):
        _need(identifier in reactions, "Explicit indexed source reaction required")
        reaction = reactions[identifier]
        _need(reaction.get("reversible") == "false", "Selected source reactions must be irreversible")
        law = _child(reaction, "kineticLaw")
        _need(law is not None and not _items(law, "listOfParameters") and not _items(law, "listOfLocalParameters"),
              "No local selected parameter shadows permitted")
        tree = _tree(_child(law, "math"))
        _need(_names(tree) <= known, "Undeclared selected source symbol")
        return tree

    # Use raw membership for the selected states only. Unrelated native
    # reactions may legitimately repeat a species reference (e.g. a dimer).
    selected = {prefix+gene for _, gene, _ in owners for prefix in ("ag_", "ig_", "m_")}
    participants = defaultdict(set); readers = defaultdict(set)
    for identifier, reaction in reactions.items():
        for side in ("listOfReactants", "listOfProducts"):
            for ref in _items(reaction, side):
                if ref.get("species") in selected:
                    participants[ref.get("species")].add(identifier)
        law = _child(reaction, "kineticLaw")
        if law is not None:
            for node in law.iter():
                if _tag(node) == "ci" and (node.text or "").strip() in selected:
                    readers[(node.text or "").strip()].add(identifier)

    cyto = volume("Cytoplasm")
    dynamic("EIF4E", "Cytoplasm")
    rows = []; counts = {"owners": len(owners), "literal_zero_factor": 0, "single_hill4": 0, "or_hill4": 0}
    for index, gene, product in owners:
        a, inactive, rna = "ag_"+gene, "ig_"+gene, "m_"+gene
        for symbol in (a, inactive, rna, product): dynamic(symbol, "Cytoplasm")
        ids = {"Gac": "vGac"+str(index), "Gin": "vGin"+str(index), "TC": "vTC"+str(index),
               "RNA_decay": "vTCd"+str(index), "TL": "vTL"+str(index)}
        trees = {name: expression(identifier) for name, identifier in ids.items()}
        for name, reactants, products in [("Gac", {inactive: 1}, {a: 1}), ("Gin", {a: 1}, {inactive: 1}),
                ("TC", {}, {rna: 1}), ("RNA_decay", {rna: 1}, {}), ("TL", {}, {product: 1})]:
            reaction = reactions[ids[name]]
            _need(_references(reaction, "listOfReactants") == reactants and
                  _references(reaction, "listOfProducts") == products, "Exact selected source stoichiometry required")
        _need(participants[a] == participants[inactive] == {ids["Gac"], ids["Gin"]}
              and participants[rna] == {ids["TC"], ids["RNA_decay"]}, "No extra selected stoichiometric participants")
        _need(readers[a] == {ids["Gin"], ids["TC"]} and readers[inactive] == {ids["Gac"]},
              "Isolated promoters may enter only their own transfers/transcription")
        coefficients = {}
        for key, name, state in [("kon", "Gac", inactive), ("koff", "Gin", a)]:
            tree = trees[name]
            _need(len(tree) == 3 and tree[0] == "times" and tree[2] == ("ci", state),
                  "Literal fixed coefficient times promoter state required")
            coefficients[key] = parameter(_ci(tree[1]))
        _need(Fraction(coefficients["kon"]["fraction"])+Fraction(coefficients["koff"]["fraction"]) > 0,
              "Positive total promoter switching required")
        tc = trees["TC"]
        _need(len(tc) == 3 and tc[0] == "times" and tc[2] == ("ci", "Cytoplasm"), "One literal TC volume factor required")
        addition = tc[1]
        _need(len(addition) == 3 and addition[0] == "plus", "Exactly basal plus induced transcription required")
        basal, induced = addition[1:]
        _need(len(basal) == 3 and basal[0] == "times" and basal[2] == ("ci", a) and
              len(induced) == 4 and induced[0] == "times" and induced[2] == ("ci", a),
              "Own-promoter basal and induced source terms required")
        coefficients["alpha"] = parameter(_ci(basal[1]))
        coefficients["beta"] = parameter(_ci(induced[1]))

        def hill_term(tree):
            _need(len(tree) == 3 and tree[0] == "power", "Literal fourth-power Hill term required")
            base = tree[1]
            _need(len(base) == 3 and base[0] == "divide", "TF divided by fixed positive Hill scale required")
            tf = _ci(base[1]); dynamic(tf)
            scale, exponent = parameter(_ci(base[2]), True), parameter(_ci(tree[2]), True)
            _need(Fraction(exponent["fraction"]) == 4, "Exact source Hill exponent4 required")
            return {"TF": tf, "K": scale, "exponent": exponent}

        factor = induced[3]; terms = []
        if factor == ("cn", "0"):
            family = "literal_zero_factor"
        else:
            _need(len(factor) == 3 and factor[0] == "divide", "Unknown transcription factor template")
            numerator, denominator = factor[1:]
            if numerator[0] == "power":
                _need(denominator == ("plus", ("cn", "1"), numerator), "Same Hill term above/below required")
                family = "single_hill4"; terms = [hill_term(numerator)]
            else:
                _need(len(numerator) == 3 and numerator[0] == "plus" and
                      denominator == ("plus", ("cn", "1"), *numerator[1:]), "Exactly two matching OR-Hill terms required")
                family = "or_hill4"; terms = [hill_term(term) for term in numerator[1:]]
                _need(terms[0]["TF"] != terms[1]["TF"], "Distinct source OR-Hill inputs required")
        counts[family] += 1
        decay = trees["RNA_decay"]
        _need(len(decay) == 4 and decay[0] == "times" and decay[2:] == (("ci", rna), ("ci", "Cytoplasm")),
              "Same-compartment sole linear RNA loss required")
        coefficients["decay"] = parameter(_ci(decay[1]), True)
        tl = trees["TL"]
        _need(len(tl) == 5 and tl[0] == "times" and tl[2] == ("ci", rna) and tl[4] == ("ci", "Cytoplasm"),
              "One own RNA and TL extent factor required")
        saturation = tl[3]
        _need(len(saturation) == 3 and saturation[0] == "divide" and saturation[1] == ("ci", "EIF4E"),
              "Literal EIF4E translation numerator required")
        denominator = saturation[2]
        _need(len(denominator) == 3 and denominator[0] == "plus" and denominator[2] == ("ci", "EIF4E"),
              "Literal positive Km plus EIF4E denominator required")
        coefficients["kappa"] = parameter(_ci(tl[1]))
        coefficients["eif4e_Km"] = parameter(_ci(denominator[1]), True)
        reaction = reactions[ids["TL"]]
        stoichiometric = set(_references(reaction, "listOfReactants")) | set(_references(reaction, "listOfProducts"))
        # A kinetic input already declared as a product (EIF4E's own birth)
        # need not appear again as a modifier. Exact TL stoichiometry above
        # remains required; no missing/extra/duplicate modifier is waived.
        expected_modifiers = {rna, "EIF4E"} - stoichiometric
        modifiers = [node.get("species") for node in _items(reaction, "listOfModifiers")]
        _need(len(modifiers) == len(expected_modifiers) and set(modifiers) == expected_modifiers,
              "TL modifiers must match kinetic inputs absent from stoichiometric roles")
        rows.append({"index": index, "gene": gene, "product": product,
            "species": {"active": a, "inactive": inactive, "RNA": rna, "EIF4E": "EIF4E"},
            "reactions": ids, "volume": dict(cyto), "parameters": coefficients,
            "transcription": {"family": family, "induced_term_upper_fraction": "0" if family == "literal_zero_factor"
                              else coefficients["beta"]["fraction"], "hill_terms": terms},
            "ast_sha256": {name: _sha(tree) for name, tree in trees.items()}})
    return {"schema": "source_birth_structure_v2", "passed": True, "source_sha256": source_sha,
        "owner_order_sha256": _sha([list(owner) for owner in owners]), "counts": counts, "rows": rows,
        "coefficient_interpretation": "exact source decimal literals", "ceilings_instantiated": False,
        "actual_initializers_bound": False, "full_network_positivity_proved": False, "physical_clock_calibrated": False,
        "domain_assumptions": ["A regular source trajectory exists on the interval considered.",
            "Actual nonnegative entry anchors and runtime/control coefficients are separately authenticated.",
            "Hill inputs are finite real values; fourth powers give a fraction in[0,1] without an amplitude bound.",
            "EIF4E remains nonnegative; positive Km alone does not establish that trajectory condition."],
        "scope": "Nominal exact-decimal structural comparison hypotheses only; no actual rate, anchor, ceiling, physical shared-stock assignment or model execution."}
