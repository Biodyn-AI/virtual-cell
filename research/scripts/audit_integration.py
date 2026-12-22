#!/usr/bin/env python3
"""Audit pinned source annotations before attempting signaling/metabolism coupling."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.semantic_audit import apply_identity_overlay, audit_gene_mapping, constructed_species_annotations, ensembl_gene_ids


def fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparced-inputs", type=Path, required=True)
    parser.add_argument("--human2-sbml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, help="Explicit annotation curation; never edits native source.")
    parser.add_argument("--sparced-sbml", type=Path, help="Inspect the final constructed model, including overridden compartments.")
    args = parser.parse_args()
    species_path = args.sparced_inputs / "Species.txt"
    compartments_path = args.sparced_inputs / "Compartments.txt"
    with species_path.open(newline="", encoding="utf-8-sig") as handle:
        species = list(csv.DictReader(handle, delimiter="\t"))
    with compartments_path.open(newline="", encoding="utf-8-sig") as handle:
        compartments = list(csv.DictReader(handle, delimiter="\t"))
    metabolic_gene_ids = set()
    # Stream the large model: the audit does not need another solver/model copy.
    for _, element in ET.iterparse(args.human2_sbml, events=("end",)):
        if element.tag.rsplit("}", 1)[-1] == "geneProduct":
            for value in element.attrib.values():
                metabolic_gene_ids.update(ensembl_gene_ids(value))
        element.clear()
    if not metabolic_gene_ids:
        raise ValueError("No explicit Ensembl gene products found in the metabolic SBML.")
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gene_mapping": audit_gene_mapping(species, metabolic_gene_ids),
        "sparced_compartments_as_declared": compartments,
        "input_files": [fingerprint(path) for path in (species_path, compartments_path, args.human2_sbml)],
        "audit_code": [fingerprint(Path(__file__)),
                       fingerprint(Path(__file__).resolve().parents[1] / "src/vhcell/semantic_audit.py")],
        "identity_references": {
            "CDH1": "https://www.ncbi.nlm.nih.gov/gene/999",
            "FZR1": "https://www.ncbi.nlm.nih.gov/gene/51343",
        },
        "integration_ready": False,
        "unresolved_interfaces": [
            "Same cell line does not establish matched medium, pretreatment, density or experimental protocol.",
            "No calibrated transformation from signaling states to metabolic kinetic constraints has been supplied.",
            "FBA fluxes are not dynamic metabolite pools, and gene annotations do not establish protein abundance.",
            "Dry mass and compartment-volume normalization require matched measurements and uncertainty.",
        ],
    }
    native_rows = None
    if args.sparced_sbml:
        import libsbml
        native_document = libsbml.readSBMLFromFile(str(args.sparced_sbml))
        native_model = native_document.getModel()
        if native_model is None:
            raise ValueError("The constructed SPARCED source has no readable model.")
        native_rows, overrides = constructed_species_annotations(species, native_model)
        report["native_gene_mapping"] = audit_gene_mapping(native_rows, metabolic_gene_ids)
        report["construction_compartment_overrides"] = overrides
        native_by_id = {row["species"]: row for row in native_rows}
        report["construction_ensembl_annotations_lost"] = [
            {"species": row["species"],
             "source_ensembl": sorted(ensembl_gene_ids(row.get("Annotation_ENSEMBL", "")))}
            for row in species
            if row["species"] in native_by_id
            and ensembl_gene_ids(row.get("Annotation_ENSEMBL", ""))
            and not ensembl_gene_ids(native_by_id[row["species"]]["Annotation_ENSEMBL"])
        ]
        report["constructed_model"] = fingerprint(args.sparced_sbml)
    if args.overlay:
        overlay = json.loads(args.overlay.read_text())
        content = species_path.read_bytes()
        git_blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if git_blob != overlay["source_species_git_blob_sha1"]:
            raise ValueError("Source Species table differs from the pinned overlay target.")
        source_manifest = json.loads((args.sparced_inputs.parent / "source_manifest.json").read_text())
        curated = apply_identity_overlay(species, overlay, source_commit=source_manifest["commit"])
        report["curated_gene_mapping"] = audit_gene_mapping(curated, metabolic_gene_ids)
        report["annotation_overlay"] = {"id": overlay["id"], **fingerprint(args.overlay)}
        if native_rows is not None:
            # The builder may discard source Ensembl IDs. Do not infer them back
            # from local species IDs or plain-text symbol labels in the XML.
            targets = {identifier for change in overlay["changes"] for identifier in change["species"]}
            target_rows = [row for row in native_rows if row["species"] in targets]
            if len(target_rows) == len(targets) and all(ensembl_gene_ids(row["Annotation_ENSEMBL"])
                                                       for row in target_rows):
                curated_native = apply_identity_overlay(native_rows, overlay, source_commit=source_manifest["commit"])
                report["curated_native_gene_mapping"] = audit_gene_mapping(curated_native, metabolic_gene_ids)
                report["native_overlay_status"] = "Applied after explicit identity checks."
            else:
                report["native_overlay_status"] = (
                    "Not applied: the constructed XML lacks the explicit Ensembl identities required by the overlay. "
                    "The separately curated input-table view remains source-provenanced evidence, not native XML annotation."
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output),
                      "shared_gene_candidates": len(report["gene_mapping"]["shared_gene_ids"]),
                      "quarantined_species": report["gene_mapping"]["quarantined_species"],
                      "integration_ready": report["integration_ready"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
