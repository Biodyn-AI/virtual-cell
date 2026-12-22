"""Transformation contracts for a separately versioned promoter hypothesis."""

import copy
import hashlib
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import xml.etree.ElementTree as ET

from vhcell.promoter_variant import create_candidate, transform_switching_laws, verify_only_promoter_changes


NS = "http://www.sbml.org/sbml/level3/version1/core"
MATH = "http://www.w3.org/1998/Math/MathML"


def source_model(volume):
    return f'''<sbml xmlns="{NS}" level="3" version="1">
 <model id="native" timeUnits="second" substanceUnits="mole" volumeUnits="litre">
  <listOfCompartments><compartment id="cell" size="{volume}" constant="true"/>
   <compartment id="other" size="7" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="ag_TP53" compartment="cell" initialConcentration="0.3" boundaryCondition="false" hasOnlySubstanceUnits="false" constant="false"/>
   <species id="ig_TP53" compartment="cell" initialConcentration="0.7" boundaryCondition="false" hasOnlySubstanceUnits="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="kon" value="0.1" constant="true"/>
   <parameter id="koff" value="0.2" constant="true"/></listOfParameters>
  <listOfReactions>
   <reaction id="vGac1" reversible="false" fast="false">
    <listOfReactants><speciesReference species="ig_TP53" stoichiometry="1" constant="true"/></listOfReactants>
    <listOfProducts><speciesReference species="ag_TP53" stoichiometry="1" constant="true"/></listOfProducts>
    <kineticLaw><math xmlns="{MATH}"><apply><times/><ci>kon</ci><ci>ig_TP53</ci></apply></math></kineticLaw>
   </reaction>
   <reaction id="vGin1" reversible="false" fast="false">
    <listOfReactants><speciesReference species="ag_TP53" stoichiometry="1" constant="true"/></listOfReactants>
    <listOfProducts><speciesReference species="ig_TP53" stoichiometry="1" constant="true"/></listOfProducts>
    <kineticLaw><math xmlns="{MATH}"><apply><times/><ci>koff</ci><ci>ag_TP53</ci></apply></math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model></sbml>'''


class PromoterVariantTests(unittest.TestCase):
    def test_only_two_laws_and_model_id_change(self):
        candidate, manifest = transform_switching_laws(source_model(2), expected_pairs=1)
        self.assertEqual(manifest["switching_reactions"], 2)
        self.assertTrue(manifest["all_other_xml_structure_unchanged"])
        self.assertEqual(manifest["changed_reaction_ids"], ["vGac1", "vGin1"])
        self.assertIn("promoter_per_second_candidate", candidate)

    def test_level_three_version_two_namespace_is_preserved(self):
        source = source_model(2).replace("level3/version1/core", "level3/version2/core").replace('version="1"', 'version="2"')
        candidate, manifest = transform_switching_laws(source, expected_pairs=1)
        self.assertEqual(ET.fromstring(candidate).tag, "{http://www.sbml.org/sbml/level3/version2/core}sbml")
        self.assertTrue(manifest["all_other_xml_structure_unchanged"])

    def test_missing_switch_pair_is_rejected(self):
        text = source_model(2).replace('id="vGin1"', 'id="unrelated"')
        with self.assertRaisesRegex(ValueError, "pair"):
            transform_switching_laws(text, expected_pairs=1)

    def test_mixed_compartments_are_rejected(self):
        text = source_model(2).replace('id="ig_TP53" compartment="cell"', 'id="ig_TP53" compartment="other"')
        with self.assertRaisesRegex(ValueError, "compartment"):
            transform_switching_laws(text, expected_pairs=1)

    def test_missing_compartment_is_rejected(self):
        text = source_model(2).replace('id="ig_TP53" compartment="cell"', 'id="ig_TP53" compartment="absent"')
        with self.assertRaisesRegex(ValueError, "compartment"):
            transform_switching_laws(text, expected_pairs=1)

    def test_parameter_changes_are_rejected_by_structural_verification(self):
        source = source_model(2)
        candidate, manifest = transform_switching_laws(source, expected_pairs=1)
        changed = candidate.replace('value="0.1"', 'value="0.5"')
        with self.assertRaisesRegex(ValueError, "Unapproved"):
            verify_only_promoter_changes(source, changed, manifest["changes"])

    def test_second_transformation_is_rejected(self):
        candidate, _ = transform_switching_laws(source_model(2), expected_pairs=1)
        with self.assertRaises(ValueError):
            transform_switching_laws(candidate, expected_pairs=1)

    def test_repeated_promoter_target_is_rejected(self):
        root = ET.fromstring(source_model(2))
        reactions = root.find(f"{{{NS}}}model/{{{NS}}}listOfReactions")
        for reaction in list(reactions):
            duplicate = copy.deepcopy(reaction)
            duplicate.set("id", reaction.get("id")[:-1] + "2")
            reactions.append(duplicate)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            transform_switching_laws(ET.tostring(root, encoding="unicode"), expected_pairs=2)

    def test_public_builder_rejects_unpinned_source_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.xml"
            target = Path(folder) / "candidate.xml"
            source.write_text(source_model(2))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                create_candidate(source, target)
            self.assertFalse(target.exists())

    def test_existing_destination_and_manifest_are_preserved_including_hard_links(self):
        # Reproduce the dangerous filesystem case on private temporary fixtures.
        # A distinct path can point to the same inode as the pristine source.
        for existing in ["hard_link", "candidate", "manifest"]:
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as folder:
                source, target = Path(folder) / "source.xml", Path(folder) / "candidate.xml"
                original = source_model(2).encode()
                source.write_bytes(original)
                old_file = target.with_suffix(".manifest.json") if existing == "manifest" else target
                if existing == "hard_link":
                    old_file.hardlink_to(source)
                else:
                    old_file.write_bytes(b"prior evidence")
                prior = old_file.read_bytes()
                with patch("vhcell.promoter_variant.NATIVE_SHA256", hashlib.sha256(original).hexdigest()), \
                     patch("vhcell.promoter_variant.transform_switching_laws",
                           side_effect=lambda text: transform_switching_laws(text, expected_pairs=1)):
                    with self.assertRaises(FileExistsError):
                        create_candidate(source, target)
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(old_file.read_bytes(), prior)
                if existing == "manifest":
                    self.assertFalse(target.exists())

    def test_two_and_five_litre_first_order_switches_match_analytic_solution(self):
        try:
            import numpy as np
            import roadrunner
        except ImportError:
            self.skipTest("Numerical backend is installed in the remote project")
        for volume in [2, 5]:
            candidate, _ = transform_switching_laws(source_model(volume), expected_pairs=1)
            simulator = roadrunner.RoadRunner(candidate)
            simulator.integrator.relative_tolerance = 1e-10
            simulator.integrator.absolute_tolerance = 1e-12
            names = list(simulator.model.getFloatingSpeciesIds())
            rates = simulator.model.getFloatingSpeciesConcentrationRates()
            self.assertAlmostEqual(float(rates[names.index("ag_TP53")]), 0.01)
            values = simulator.simulate(0, 20, 41, selections=["time", "[ag_TP53]", "[ig_TP53]"])
            expected = 1/3 + (0.3 - 1/3) * np.exp(-0.3 * values[:, 0])
            np.testing.assert_allclose(values[:, 1], expected, rtol=2e-8, atol=1e-10)
            np.testing.assert_allclose(values[:, 1] + values[:, 2], 1, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
