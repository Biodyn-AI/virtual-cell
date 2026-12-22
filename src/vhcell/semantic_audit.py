"""Audit explicit gene annotations without inferring biochemical equivalence."""

from __future__ import annotations

import re


def ensembl_gene_ids(annotation: str) -> set[str]:
    """Read stable human Ensembl gene IDs, including SBML's ``G_`` prefix."""
    return set(re.findall(r"ENSG[0-9]{11}(?![0-9])", annotation))


def apply_identity_overlay(species_rows: list[dict[str, str]], overlay: dict, *, source_commit: str) -> list[dict[str, str]]:
    """Return separately curated annotations, retaining all original input rows.

    The caller also verifies the original file hash. Require every declared
    species/old identifier to match before issuing a curated view; a similar
    display name is never sufficient to apply a correction to another source.
    """
    if overlay["source_commit"] != source_commit:
        raise ValueError("Annotation overlay belongs to a different source commit.")
    curated = [dict(row) for row in species_rows]
    for change in overlay["changes"]:
        found = []
        for row in curated:
            if row.get("species") not in change["species"]:
                continue
            ensembl = row.get("Annotation_ENSEMBL", "").split()
            symbols = row.get("Annotation_HGNC", "").split()
            if change["old_ensembl"] not in ensembl or change["old_symbol"] not in symbols:
                raise ValueError(f"Original identity does not match overlay for {row['species']}.")
            row["Annotation_ENSEMBL"] = " ".join(change["new_ensembl"] if token == change["old_ensembl"] else token
                                                for token in ensembl)
            row["Annotation_HGNC"] = " ".join(change["new_symbol"] if token == change["old_symbol"] else token
                                             for token in symbols)
            found.append(row["species"])
        if sorted(found) != sorted(change["species"]):
            raise ValueError("Annotation overlay requires each declared source species exactly once.")
    return curated


def constructed_species_annotations(source_rows: list[dict[str, str]], model) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Read final SBML identities/compartments instead of assuming CSV survives.

    SPARCED's builder reconstructs mRNA species using OmicsData compartment
    assignments. Retain source gene symbols only when the final Ensembl set
    agrees; neither a reused local ID nor an old compartment is sufficient.
    """
    source_by_id = {row["species"]: row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ValueError("Source species IDs must be unique before construction audit.")
    native_rows, overrides = [], []
    for species in model.getListOfSpecies():
        identifiers = ensembl_gene_ids(species.getAnnotationString())
        source = source_by_id.get(species.getId())
        gene_symbols = ""
        if source is not None and identifiers == ensembl_gene_ids(source.get("Annotation_ENSEMBL", "")):
            gene_symbols = source.get("Annotation_HGNC", "")
        native_rows.append({"species": species.getId(), "compartment": species.getCompartment(),
                            "Annotation_ENSEMBL": " ".join(sorted(identifiers)),
                            "Annotation_HGNC": gene_symbols})
        if source is not None and source.get("compartment") != species.getCompartment():
            overrides.append({"species": species.getId(), "source_compartment": source.get("compartment", ""),
                              "native_compartment": species.getCompartment()})
    return native_rows, overrides


def audit_gene_mapping(species_rows: list[dict[str, str]], metabolic_gene_ids: set[str]) -> dict:
    """Find annotation overlaps and known conflicts, leaving source models intact.

    Multiple gene annotations may describe a complex or lumped alternative
    proteins. They are counted explicitly and are never promoted to shared pools.
    The Cdh1 flag is scoped to the selected SPARCED cell-cycle states; it does not
    assert that every use of the legitimate CDH1 gene symbol is erroneous.
    """
    signaling_gene_ids: set[str] = set()
    unquarantined_gene_ids: set[str] = set()
    unannotated = 0
    multi_gene = 0
    issues = []
    quarantined = []
    quarantined_gene_ids: set[str] = set()
    for row in species_rows:
        gene_ids = ensembl_gene_ids(row.get("Annotation_ENSEMBL", ""))
        signaling_gene_ids.update(gene_ids)
        unannotated += not gene_ids
        multi_gene += len(gene_ids) > 1
        if row.get("species") in {"Cdh1a", "Cdh1i", "m_CDH1"} and "ENSG00000039068" in gene_ids:
            quarantined.append(row["species"])
            quarantined_gene_ids.add("ENSG00000039068")
            issues.append({
                "code": "cdh1_fzr1_identity_conflict",
                "severity": "blocks_gene_level_coupling",
                "species": row["species"],
                "upstream_ensembl": "ENSG00000039068",
                "upstream_gene": "CDH1 (E-cadherin)",
                "cell_cycle_candidate": "FZR1 / ENSG00000105325 (APC/C coactivator Cdh1)",
                "action": "Quarantine this mapping; reconcile topology, omics and parameter provenance before a separate model correction.",
            })
        if (row.get("species") in {"CytoCm", "Mactive_CytoCm", "CytoCr", "CytoC", "CytoC_Apaf"}
                and "ENSG00000179091" in gene_ids):
            quarantined.append(row["species"])
            quarantined_gene_ids.add("ENSG00000179091")
            issues.append({
                "code": "cytochrome_c_c1_identity_conflict",
                "severity": "blocks_gene_level_coupling",
                "species": row["species"],
                "upstream_ensembl": "ENSG00000179091",
                "upstream_gene": "CYC1 (Complex III cytochrome c1)",
                "apoptosis_candidate": "CYCS / ENSG00000172115 (somatic cytochrome c)",
                "action": "Quarantine the respiratory-chain bridge; reconcile apoptosis topology and the native CYCS transcript before a separate correction.",
            })
        if row.get("species") == "m_CDK6" and "ENSG00000124762" in gene_ids:
            quarantined.append(row["species"])
            quarantined_gene_ids.add("ENSG00000124762")
            issues.append({
                "code": "cdk6_cdkn1a_identity_conflict",
                "severity": "blocks_gene_level_coupling",
                "species": row["species"],
                "upstream_ensembl": "ENSG00000124762",
                "upstream_gene": "CDKN1A (p21)",
                "source_symbol": "CDK6",
                "candidate_identity": "CDK6 / ENSG00000105810",
                "action": "Quarantine this RNA annotation; preserve legitimate CDKN1A entries and native equations.",
            })
        if row.get("species") not in quarantined:
            unquarantined_gene_ids.update(gene_ids)
    return {
        "species_rows": len(species_rows),
        "signaling_annotated_gene_count": len(signaling_gene_ids),
        "metabolic_gene_count": len(metabolic_gene_ids),
        "shared_gene_ids": sorted(signaling_gene_ids & metabolic_gene_ids),
        "unquarantined_shared_gene_ids": sorted(unquarantined_gene_ids & metabolic_gene_ids),
        "multi_gene_species_count": multi_gene,
        "unannotated_species_count": unannotated,
        "quarantined_species": sorted(quarantined),
        "quarantined_gene_ids": sorted(quarantined_gene_ids),
        "quarantine_scope": "Affected species annotations only. A gene can also have a separately valid unquarantined source annotation; every biochemical form still requires review.",
        "issues": issues,
        "causal_coupling_established": False,
        "interpretation": "Shared gene annotations are mapping candidates, not identical biochemical states or validated causal interfaces.",
    }
