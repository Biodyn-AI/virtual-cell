"""Nonstationary clock tests independent of the large signaling system."""

import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

spec = importlib.util.spec_from_file_location(
    "promoter_transient", Path(__file__).parents[1] / "scripts/evaluate_promoter_transient.py")
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)

TOY = '''<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="pair" timeUnits="second" substanceUnits="mole" volumeUnits="litre">
  <listOfCompartments><compartment id="cell" size="2" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="ag_X" compartment="cell" initialConcentration="0.3" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
   <species id="ig_X" compartment="cell" initialConcentration="0.7" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="kon" value="0.1" constant="true"/><parameter id="koff" value="0.2" constant="true"/></listOfParameters>
  <listOfReactions>
   <reaction id="vGac1" reversible="false"><listOfReactants><speciesReference species="ig_X" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="ag_X" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>kon</ci><ci>ig_X</ci></apply></math></kineticLaw></reaction>
   <reaction id="vGin1" reversible="false"><listOfReactants><speciesReference species="ag_X" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="ig_X" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>koff</ci><ci>ag_X</ci></apply></math></kineticLaw></reaction>
  </listOfReactions>
 </model></sbml>'''


class PromoterTransientTests(unittest.TestCase):
    def test_existing_output_directory_and_artifacts_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "existing"
            output.mkdir()
            marker = output / "summary.json"
            marker.write_bytes(b"retained evidence")
            with self.assertRaisesRegex(ValueError, "fresh"):
                experiment.fresh_output_directory(output)
            self.assertEqual(marker.read_bytes(), b"retained evidence")

    def test_native_and_candidate_clocks_differ_by_inverse_volume(self):
        native = experiment.relaxation_clock(0.0005, 0.005, 1.75e-12, "native")
        candidate = experiment.relaxation_clock(0.0005, 0.005, 1.75e-12, "candidate")
        self.assertAlmostEqual(native / candidate, 1 / 1.75e-12)
        self.assertAlmostEqual(1 / candidate, 181.8181818181818)

    def test_degenerate_and_nonfinite_clock_inputs_are_rejected(self):
        for activation, inactivation, volume in [(0, .2, 2), (.1, -.2, 2), (.1, .2, 0), (float("nan"), .2, 2)]:
            with self.assertRaises(ValueError):
                experiment.relaxation_clock(activation, inactivation, volume, "native")

    def test_all_off_solution_distinguishes_the_two_clocks(self):
        volume = 1.75e-12
        native_rate = experiment.relaxation_clock(0.0005, 0.005, volume, "native")
        times = [0, 1 / native_rate, 1 / 0.0055]
        native = experiment.analytic_all_off(1, 0.0005, 0.005, native_rate, times)
        candidate = experiment.analytic_all_off(1, 0.0005, 0.005, 0.0055, times)
        equilibrium = 1 / 11
        self.assertAlmostEqual(native[1][0] / equilibrium, 1 - math.exp(-1))
        self.assertLess(candidate[1][0] / equilibrium, 2e-12)
        self.assertAlmostEqual(candidate[2][0] / equilibrium, 1 - math.exp(-1))
        self.assertEqual(native[2][0], equilibrium)

    def test_small_time_solution_is_stable_and_preserves_total(self):
        values = experiment.analytic_all_off(0.003, 0.0005, 0.005, 0.0055, [0, 1e-12, 3600])
        self.assertGreater(values[1][0], 0)
        for active, inactive in values:
            self.assertAlmostEqual(active + inactive, 0.003)
            self.assertGreaterEqual(active, 0)
            self.assertGreaterEqual(inactive, 0)

    def test_exact_pair_description_preserves_total_and_parameters(self):
        pair = experiment.inspect_closed_pair(TOY, "X", "native")
        self.assertEqual(pair["native_total_concentration"], 1)
        self.assertEqual(pair["reaction_ids"], ["vGac1", "vGin1"])
        self.assertAlmostEqual(pair["relaxation_per_second"], 0.15)
        self.assertTrue(pair["closed_promoter_subsystem_verified"])

    def test_candidate_requires_the_exact_local_volume_multiplier(self):
        candidate = TOY.replace('<ci>ig_X</ci></apply>', '<ci>ig_X</ci><ci>cell</ci></apply>').replace('<ci>ag_X</ci></apply>', '<ci>ag_X</ci><ci>cell</ci></apply>')
        self.assertAlmostEqual(experiment.inspect_closed_pair(candidate, "X", "candidate")["relaxation_per_second"], 0.3)
        with self.assertRaisesRegex(ValueError, "kinetic"):
            experiment.inspect_closed_pair(TOY, "X", "candidate")

    def test_missing_switch_pair_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "switch"):
            experiment.inspect_closed_pair(TOY.replace('id="vGac1"', 'id="other"'), "X", "native")

    def test_extra_promoter_inflow_is_rejected(self):
        extra = '<reaction id="extra" reversible="false"><listOfProducts><speciesReference species="ag_X" stoichiometry="1" constant="true"/></listOfProducts></reaction>'
        with self.assertRaisesRegex(ValueError, "closed"):
            experiment.inspect_closed_pair(TOY.replace('</listOfReactions>', extra + '</listOfReactions>'), "X", "native")

    def test_regulator_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "kinetic"):
            experiment.inspect_closed_pair(TOY.replace('<ci>kon</ci>', '<ci>kon</ci><ci>regulator</ci>'), "X", "native")

    def test_isolated_backend_trajectory_matches_analytic_projection(self):
        try:
            import libsbml
            import numpy as np
            import roadrunner
        except ImportError:
            self.skipTest("Numerical backend is installed remotely")
        pair = experiment.inspect_closed_pair(TOY, "X", "native")
        isolated = experiment.isolate_promoter(TOY, pair, "native_X")
        model = roadrunner.RoadRunner(isolated)
        model.integrator.relative_tolerance = 1e-10
        model.integrator.absolute_tolerance = 1e-12
        values = model.simulate(0, 20, 41, selections=["time", "[ag_X]", "[ig_X]"])
        expected = experiment.analytic_all_off(1, 0.1, 0.2, 0.15, values[:, 0])
        np.testing.assert_allclose(values[:, 1:], expected, rtol=1e-8, atol=1e-10)
        times = [0, 1e-9, .1, 1, 20]
        observed = experiment.simulate_isolated(isolated, times, ["ag_X", "ig_X"], 1)
        np.testing.assert_array_equal(observed[:, 0], times)
        np.testing.assert_allclose(observed[:, 1:], experiment.analytic_all_off(1, .1, .2, .15, times), rtol=1e-8, atol=1e-10)

    def test_projection_preserves_root_annotation_namespace_bindings(self):
        try:
            import libsbml
        except ImportError:
            self.skipTest("SBML parser is installed remotely")
        annotated = TOY.replace('level="3"', 'xmlns:q="http://www.w3.org/1999/02/22-rdf-syntax-ns#" level="3"', 1)
        annotated = annotated.replace('initialConcentration="0.3" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>',
            'initialConcentration="0.3" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"><annotation><q:RDF><q:Description q:about="#ag_X"/></q:RDF></annotation></species>', 1)
        pair = experiment.inspect_closed_pair(annotated, "X", "native")
        projection = experiment.isolate_promoter(annotated, pair, "annotation_diagnostic")
        self.assertIsNotNone(ET.fromstring(projection))


if __name__ == "__main__":
    unittest.main()
