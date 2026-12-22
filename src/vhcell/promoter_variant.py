"""A separate promoter-rate hypothesis; never modifies the native model.

Only verified promoter kinetic laws and the model identifier may change. The
source's undeclared units and cytoplasmic-reference initialization remain as-is.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


NATIVE_SHA256 = "b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c"
CANDIDATE_ID = "SPARCEDo4a_v1_promoter_per_second_candidate_v1"
SUPPORTED_CORE = {f"http://www.sbml.org/sbml/level3/version{version}/core" for version in [1, 2]}
MATH = "http://www.w3.org/1998/Math/MathML"


def _tag(name):
    # libSBML/Antimony exports this pinned model as L3V2. Tiny controls also
    # exercise L3V1; preserve the source namespace rather than converting it.
    return f"{{*}}{name}"


def _structure(element):
    """Compare every XML attribute, value and child, ignoring indentation only."""
    return [element.tag, sorted(element.attrib.items()), (element.text or "").strip(),
            [_structure(child) for child in element]]


def _digest_structure(element):
    return hashlib.sha256(json.dumps(_structure(element), separators=(",", ":")).encode()).hexdigest()


def _promoter_records(root, expected_pairs):
    if root.tag not in {f"{{{namespace}}}sbml" for namespace in SUPPORTED_CORE}:
        raise ValueError("Unsupported SBML core namespace")
    model = root.find(_tag("model"))
    if model is None:
        raise ValueError("Missing SBML model")
    species = {entry.get("id"): entry for entry in model.findall(f"{_tag('listOfSpecies')}/{_tag('species')}")}
    compartments = {entry.get("id"): entry for entry in model.findall(f"{_tag('listOfCompartments')}/{_tag('compartment')}")}
    parameters = {entry.get("id"): entry for entry in model.findall(f"{_tag('listOfParameters')}/{_tag('parameter')}")}
    reactions = model.findall(f"{_tag('listOfReactions')}/{_tag('reaction')}")
    by_id = {entry.get("id"): entry for entry in reactions}
    if len(by_id) != len(reactions):
        raise ValueError("Repeated reaction identifier")
    selected = {identifier for identifier in by_id if identifier.startswith(("vGac", "vGin"))}
    expected = {f"{prefix}{index}" for prefix in ["vGac", "vGin"] for index in range(1, expected_pairs + 1)}
    if selected != expected:
        raise ValueError("Missing or unexpected promoter switch pair")
    records, targeted = [], set()
    for index in range(1, expected_pairs + 1):
        pair = []
        for prefix in ["vGac", "vGin"]:
            reaction = by_id[prefix + str(index)]
            reactants = reaction.findall(f"{_tag('listOfReactants')}/{_tag('speciesReference')}")
            products = reaction.findall(f"{_tag('listOfProducts')}/{_tag('speciesReference')}")
            if len(reactants) != 1 or len(products) != 1:
                raise ValueError("Expected exactly one promoter reactant and product")
            if any(float(entry.get("stoichiometry", "1")) != 1 or entry.get("constant") != "true"
                   for entry in reactants + products):
                raise ValueError("Unexpected promoter stoichiometry")
            substrate, product = reactants[0].get("species"), products[0].get("species")
            if substrate not in species or product not in species:
                raise ValueError("Missing promoter species")
            gene = substrate[3:]
            expected_substrate, expected_product = (("ig_" + gene, "ag_" + gene) if prefix == "vGac"
                                                     else ("ag_" + gene, "ig_" + gene))
            if substrate != expected_substrate or product != expected_product:
                raise ValueError("Unexpected promoter switching targets")
            compartment = species[substrate].get("compartment")
            if compartment != species[product].get("compartment") or compartment not in compartments:
                raise ValueError("Mixed or missing promoter compartment")
            volume = compartments[compartment]
            if volume.get("constant") != "true" or not math.isfinite(float(volume.get("size", "nan"))) or float(volume.get("size", "0")) <= 0:
                raise ValueError("Promoter compartment must have a constant positive volume")
            if any(species[identifier].get("hasOnlySubstanceUnits") != "false"
                   or species[identifier].get("boundaryCondition") != "false"
                   or species[identifier].get("constant") != "false"
                   for identifier in [substrate, product]):
                raise ValueError("Expected floating concentration-valued promoter states")
            math_node = reaction.find(f"{_tag('kineticLaw')}/{{{MATH}}}math")
            expression = math_node[0] if math_node is not None and len(math_node) == 1 else None
            if (expression is None or expression.tag != f"{{{MATH}}}apply" or len(expression) != 3
                    or expression[0].tag != f"{{{MATH}}}times"
                    or any(node.tag != f"{{{MATH}}}ci" for node in expression[1:])):
                raise ValueError("Expected an unmodified two-symbol first-order switching law")
            names = [(node.text or "").strip() for node in expression[1:]]
            rate_parameters = [name for name in names if name in parameters]
            if len(rate_parameters) != 1 or names.count(substrate) != 1:
                raise ValueError("Switch law must contain one rate parameter and its substrate")
            parameter = parameters[rate_parameters[0]]
            if parameter.get("constant") != "true" or not math.isfinite(float(parameter.get("value", "nan"))) or float(parameter.get("value", "-1")) < 0:
                raise ValueError("Switch rate must be a constant nonnegative finite parameter")
            pair.append(gene)
            records.append({"reaction": reaction.get("id"), "gene": gene,
                            "compartment": compartment, "volume_litre": float(volume.get("size")),
                            "parameter": parameter.get("id"), "parameter_value": float(parameter.get("value")),
                            "declared_parameter_units": parameter.get("units", ""),
                            "source_math_xml": ET.tostring(math_node, encoding="unicode")})
        if pair[0] != pair[1]:
            raise ValueError("Switch pair targets different genes")
        if pair[0] in targeted:
            raise ValueError("Repeated promoter target")
        targeted.add(pair[0])
    return records


def verify_only_promoter_changes(source, candidate, records):
    """Fail if any structure beyond allowed math nodes and model ID changed."""
    original = ET.fromstring(source)
    restored = ET.fromstring(candidate)
    original_model, restored_model = original.find(_tag("model")), restored.find(_tag("model"))
    if restored_model is None or restored_model.get("id") != CANDIDATE_ID:
        raise ValueError("Unexpected candidate model identifier")
    restored_model.set("id", original_model.get("id"))
    by_id = {entry.get("id"): entry for entry in restored_model.findall(f"{_tag('listOfReactions')}/{_tag('reaction')}")}
    for record in records:
        law = by_id[record["reaction"]].find(_tag("kineticLaw"))
        current = law.find(f"{{{MATH}}}math")
        expected = ET.fromstring(record["source_math_xml"])
        old_expression = copy.deepcopy(expected[0])
        expected.remove(expected[0])
        product = ET.SubElement(expected, f"{{{MATH}}}apply")
        ET.SubElement(product, f"{{{MATH}}}times")
        product.append(old_expression)
        ET.SubElement(product, f"{{{MATH}}}ci").text = record["compartment"]
        if _structure(current) != _structure(expected):
            raise ValueError("Candidate switching law differs from the exact volume multiplier")
        position = list(law).index(current)
        law.remove(current)
        law.insert(position, ET.fromstring(record["source_math_xml"]))
    if _structure(original) != _structure(restored):
        raise ValueError("Unapproved XML structure changed outside promoter laws/model ID")
    return _digest_structure(original)


def transform_switching_laws(source: str, expected_pairs: int = 141):
    """Clone XML and multiply each audited first-order switch law by local volume."""
    root = ET.fromstring(source)
    records = _promoter_records(root, expected_pairs)
    model = root.find(_tag("model"))
    if model.get("id") == CANDIDATE_ID:
        raise ValueError("Already transformed candidate cannot be transformed again")
    model.set("id", CANDIDATE_ID)
    by_id = {entry.get("id"): entry for entry in model.findall(f"{_tag('listOfReactions')}/{_tag('reaction')}")}
    for record in records:
        math_node = by_id[record["reaction"]].find(f"{_tag('kineticLaw')}/{{{MATH}}}math")
        expression = math_node[0]
        math_node.remove(expression)
        product = ET.SubElement(math_node, f"{{{MATH}}}apply")
        ET.SubElement(product, f"{{{MATH}}}times")
        product.append(expression)
        ET.SubElement(product, f"{{{MATH}}}ci").text = record["compartment"]
    candidate = ET.tostring(root, encoding="unicode", xml_declaration=True)
    signature = verify_only_promoter_changes(source, candidate, records)
    return candidate, {"candidate_model_id": CANDIDATE_ID, "promoter_pairs": expected_pairs,
                       "switching_reactions": len(records),
                       "changed_reaction_ids": [record["reaction"] for record in records],
                       "all_other_xml_structure_unchanged": True,
                       "source_structure_sha256": signature, "changes": records}


def create_candidate(source_path: Path, destination: Path):
    """Create an explicitly pinned candidate, never replacing its native source."""
    source_path, destination = Path(source_path).resolve(), Path(destination).resolve()
    if source_path == destination:
        raise ValueError("Candidate destination must differ from native source")
    manifest_path = destination.with_suffix(".manifest.json")
    for path in (destination, manifest_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Preserve existing artifacts; choose a fresh destination: {path}")
    source_bytes = source_path.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != NATIVE_SHA256:
        raise ValueError("Native source SHA-256 does not match the pinned model")
    candidate, manifest = transform_switching_laws(source_bytes.decode())
    candidate_bytes = candidate.encode()
    if len(candidate_bytes) > 10_000_000:
        raise ValueError("Candidate exceeds the initial artifact budget")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also refuses an alias made between the preflight and
    # this write. Path inequality alone cannot protect against native hard links.
    with destination.open("xb") as output:
        output.write(candidate_bytes)
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != NATIVE_SHA256:
        raise ValueError("Native source file changed during candidate construction")
    manifest.update({"created_at_utc": datetime.now(timezone.utc).isoformat(),
                     "status": "separately_versioned_research_hypothesis_not_default_or_validated",
                     "native_model_sha256": NATIVE_SHA256,
                     "upstream_release": "SPARCED v1.3.0",
                     "upstream_commit": "c6aacb7ee7c961e1b6b21853c3360e844cc7b13d",
                     "source_license": "GPL-2.0",
                     "transformer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "candidate_model_sha256": hashlib.sha256(candidate_bytes).hexdigest(),
                     "native_model_path": str(source_path), "candidate_model_path": str(destination),
                     "native_file_unchanged": True,
                     "unchanged": ["all initial concentrations", "all parameters and constants", "all compartments",
                                   "all gene locations", "all non-switching mathematics", "all source unit declarations"],
                     "limitations": ["Switch-rate inverse-second interpretation is an explicit hypothesis",
                                     "Extent and switching-parameter unit declarations remain incomplete",
                                     "Cytoplasmic-reference gene normalization is unresolved and preserved",
                                     "No experimental accuracy or physical division claim"]})
    with manifest_path.open("x") as output:
        output.write(json.dumps(manifest, indent=2) + "\n")
    return destination, manifest
