"""Gene identity and coarse-graining safeguards for cross-model mapping."""

import unittest

from vhcell.semantic_audit import apply_identity_overlay, audit_gene_mapping, constructed_species_annotations, ensembl_gene_ids


class GeneMappingTests(unittest.TestCase):
    def test_constructed_model_compartment_overrides_the_input_table(self):
        try:
            import libsbml
        except ImportError:
            self.skipTest("libSBML is installed in the remote model environment")
        document = libsbml.SBMLDocument(3, 2)
        model = document.createModel()
        compartment = model.createCompartment()
        compartment.setId("Nucleus")
        compartment.setConstant(True)
        species = model.createSpecies()
        species.setId("m_TP53")
        species.setCompartment("Nucleus")
        species.setAnnotation('<annotation><identity xmlns="https://example.org/fixture" gene="ENSG00000141510"/></annotation>')
        source = [{"species": "m_TP53", "compartment": "Cytoplasm",
                   "Annotation_ENSEMBL": "ENSG00000141510", "Annotation_HGNC": "TP53"}]
        native, overrides = constructed_species_annotations(source, model)
        self.assertEqual(native[0]["compartment"], "Nucleus")
        self.assertEqual(native[0]["Annotation_HGNC"], "TP53")
        self.assertEqual(overrides, [{"species": "m_TP53", "source_compartment": "Cytoplasm",
                                     "native_compartment": "Nucleus"}])
        # The actual builder keeps symbols as plain text and drops Ensembl IDs.
        # A matching local ID/symbol must not recreate a lost native annotation.
        species.setAnnotation('<annotation>TP53</annotation>')
        native, _ = constructed_species_annotations(source, model)
        self.assertEqual(native[0]["Annotation_ENSEMBL"], "")
        self.assertEqual(native[0]["Annotation_HGNC"], "")

    def overlay(self):
        return {"source_commit": "pin", "changes": [{"species": ["CytoC_Apaf"],
                "old_ensembl": "ENSG00000179091", "new_ensembl": "ENSG00000172115",
                "old_symbol": "CYC1", "new_symbol": "CYCS"}]}

    def test_identity_overlay_preserves_original_and_other_complex_members(self):
        rows = [{"species": "CytoC_Apaf", "Annotation_ENSEMBL": "ENSG00000179091 ENSG00000120868",
                 "Annotation_HGNC": "CYC1 APAF1", "IC_Xinitialized": "4.12E-07"}]
        curated = apply_identity_overlay(rows, self.overlay(), source_commit="pin")
        self.assertEqual(rows[0]["Annotation_HGNC"], "CYC1 APAF1")
        self.assertEqual(curated[0]["Annotation_HGNC"], "CYCS APAF1")
        self.assertEqual(curated[0]["Annotation_ENSEMBL"], "ENSG00000172115 ENSG00000120868")
        self.assertEqual(curated[0]["IC_Xinitialized"], "4.12E-07")

    def test_identity_overlay_rejects_a_different_source_or_missing_species(self):
        with self.assertRaises(ValueError):
            apply_identity_overlay([], self.overlay(), source_commit="wrong")
        with self.assertRaises(ValueError):
            apply_identity_overlay([], self.overlay(), source_commit="pin")

    def test_prefixed_identifiers_are_read_without_matching_a_display_name(self):
        self.assertEqual(ensembl_gene_ids("G_ENSG00000105325 ENSG00000039068"),
                         {"ENSG00000105325", "ENSG00000039068"})
        self.assertEqual(ensembl_gene_ids("CDH1"), set())

    def test_partial_lumped_annotation_is_not_a_resolved_shared_pool(self):
        rows = [{"species": "lumped_enzyme", "Annotation_ENSEMBL": "ENSG00000105325 ENSG00000039068"}]
        audit = audit_gene_mapping(rows, {"ENSG00000105325"})
        self.assertEqual(audit["shared_gene_ids"], ["ENSG00000105325"])
        self.assertEqual(audit["multi_gene_species_count"], 1)
        self.assertFalse(audit["causal_coupling_established"])

    def test_cell_cycle_cdh1_e_cadherin_collision_is_quarantined(self):
        rows = [{"species": "Cdh1a", "Annotation_ENSEMBL": "ENSG00000039068",
                 "Annotation_HGNC": "CDH1"}]
        audit = audit_gene_mapping(rows, {"ENSG00000039068"})
        self.assertEqual(audit["shared_gene_ids"], ["ENSG00000039068"])
        self.assertEqual(audit["quarantined_species"], ["Cdh1a"])
        self.assertEqual(audit["issues"][0]["code"], "cdh1_fzr1_identity_conflict")

    def test_unannotated_species_are_counted_without_guessing_their_identity(self):
        audit = audit_gene_mapping([{"species": "ATP", "Annotation_ENSEMBL": ""}], set())
        self.assertEqual(audit["unannotated_species_count"], 1)
        self.assertEqual(audit["shared_gene_ids"], [])

    def test_mrna_of_the_quarantined_cell_cycle_mapping_is_not_joined_silently(self):
        rows = [{"species": "m_CDH1", "Annotation_ENSEMBL": "ENSG00000039068",
                 "Annotation_HGNC": "CDH1"}]
        audit = audit_gene_mapping(rows, {"ENSG00000039068"})
        self.assertEqual(audit["quarantined_species"], ["m_CDH1"])

    def test_apoptosis_cytochrome_c_is_not_mapped_to_respiratory_cytochrome_c1(self):
        rows = [{"species": "CytoC", "Annotation_ENSEMBL": "ENSG00000179091",
                 "Annotation_HGNC": "CYC1"},
                {"species": "m_CYCS", "Annotation_ENSEMBL": "ENSG00000172115",
                 "Annotation_HGNC": "CYCS"}]
        audit = audit_gene_mapping(rows, {"ENSG00000179091"})
        self.assertEqual(audit["shared_gene_ids"], ["ENSG00000179091"])
        self.assertEqual(audit["unquarantined_shared_gene_ids"], [])
        self.assertEqual(audit["quarantined_species"], ["CytoC"])
        self.assertEqual(audit["issues"][0]["code"], "cytochrome_c_c1_identity_conflict")

    def test_cdk6_copy_of_p21_identifier_is_quarantined_without_discarding_valid_p21(self):
        wrong = {"species": "m_CDK6", "Annotation_ENSEMBL": "ENSG00000124762", "Annotation_HGNC": "CDK6"}
        valid = {"species": "m_CDKN1A", "Annotation_ENSEMBL": "ENSG00000124762", "Annotation_HGNC": "CDKN1A"}
        isolated = audit_gene_mapping([wrong], {"ENSG00000124762"})
        self.assertEqual(isolated["unquarantined_shared_gene_ids"], [])
        both = audit_gene_mapping([wrong, valid], {"ENSG00000124762"})
        self.assertEqual(both["quarantined_species"], ["m_CDK6"])
        self.assertEqual(both["unquarantined_shared_gene_ids"], ["ENSG00000124762"])
        self.assertEqual(both["issues"][0]["code"], "cdk6_cdkn1a_identity_conflict")


if __name__ == "__main__":
    unittest.main()
