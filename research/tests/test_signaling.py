"""Checks for preserving the upstream model and auditing numerical results."""

import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vhcell.signaling import (
    SPARCED_COMMIT, acquire_inputs, builder_source,
    validate_trajectory, convergence_error, inspect_sbml_units, upstream_test_protocol,
)


class SignalingBaselineTests(unittest.TestCase):
    def test_builder_keeps_equations_and_stops_before_solver_compilation(self):
        notebook = {"cells": [
            {"cell_type": "code", "source": ["import amici\nimport numpy as np\nimport pandas as pd\n"]},
            {"cell_type": "code", "source": [
                "coefficient = np.float('0.25')\n",
                "cc_mrna = pd.read_csv('Initializer.txt', squeeze=True)\n",
                "stoichiometry = pd.read_csv('StoicMat.txt', header=None)\n",
                "ratelaw_sheet = np.array([np.array(row) for row in rows])\n",
                "declaration = '  Compartment %s; '\n",
                "species_keyword = '  Species '\n",
                "value = cc_mrna[c]\n",
                "formula = 'k1*S1/(k2+S1)'\n",
            ]},
            {"cell_type": "code", "source": ["writer.writeSBML(sbml_doc, sbml_file)\n"]},
            {"cell_type": "code", "source": ["raise RuntimeError('AMICI compilation must not run')\n"]},
        ]}
        source, changes = builder_source(notebook)
        self.assertNotIn("import amici", source)
        self.assertNotIn("RuntimeError", source)
        self.assertIn("formula = 'k1*S1/(k2+S1)'", source)
        self.assertIn("float('0.25')", source)
        self.assertIn(".squeeze('columns')", source)
        self.assertIn("cc_mrna.iloc[c]", source)
        self.assertIn("low_memory=False", source)
        self.assertIn("dtype=object", source)
        self.assertIn("'  compartment %s; '", source)
        self.assertIn("'  species '", source)
        self.assertGreater(changes["numpy_float_alias"], 0)
        ast.parse(source)

    def test_builder_refuses_an_unrecognized_notebook(self):
        with self.assertRaisesRegex(ValueError, "SBML write"):
            builder_source({"cells": [{"cell_type": "code", "source": ["pass"]}]})

    def test_trajectory_audit_distinguishes_noise_from_negative_concentrations(self):
        self.assertTrue(validate_trajectory([[0, 1], [1, -1e-12]])["passed"])
        self.assertFalse(validate_trajectory([[0, 1], [1, -0.1]])["passed"])
        self.assertFalse(validate_trajectory([[0, 1], [1, float("nan")]])["passed"])

    def test_convergence_comparison_handles_zero_species(self):
        self.assertEqual(convergence_error([[0, 0], [1, 0]], [[0, 0], [1, 0]]), 0)
        self.assertGreater(convergence_error([[0, 1], [1, 1]], [[0, 2], [1, 2]]), 1)

    def test_convergence_refuses_different_time_grids(self):
        with self.assertRaisesRegex(ValueError, "time grid"):
            convergence_error([[0, 1], [1, 1]], [[0, 1], [2, 1]])

    def test_cached_inputs_are_checked_against_original_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            target = cache / "input_files/Compartments.txt"
            target.parent.mkdir()
            target.write_text("changed input")
            (cache / "source_manifest.json").write_text(json.dumps({
                "repository": "marcbirtwistle/SPARCED", "commit": SPARCED_COMMIT,
                "assets": [{"path": "input_files/Compartments.txt",
                            "sha256": hashlib.sha256(b"original input").hexdigest()}],
            }))
            with patch("urllib.request.urlopen", side_effect=RuntimeError("Network must not be used")):
                with self.assertRaisesRegex(ValueError, "upstream (input|size).*(changed|mismatch)"):
                    acquire_inputs(cache)

    def test_unmanifested_cache_cannot_be_labeled_as_the_pinned_upstream_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            target = cache / "input_files/Compartments.txt"
            target.parent.mkdir()
            target.write_bytes(b"untrusted cached content".ljust(165, b" "))
            with patch("urllib.request.urlopen", side_effect=RuntimeError("Network must not be used")):
                with self.assertRaisesRegex(ValueError, "Pinned upstream input.*mismatch"):
                    acquire_inputs(cache)

    def test_declared_nanomolar_units_are_verified_before_labeling_results(self):
        source = '''<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core">
          <model id="test" substanceUnits="nano" volumeUnits="litre" timeUnits="second">
            <listOfUnitDefinitions><unitDefinition id="nano"><listOfUnits>
              <unit kind="mole" scale="-9" exponent="1" multiplier="1"/>
            </listOfUnits></unitDefinition></listOfUnitDefinitions>
            <listOfCompartments><compartment id="cell" size="4e-12"/></listOfCompartments>
            <listOfSpecies><species id="S" compartment="cell" hasOnlySubstanceUnits="false"/></listOfSpecies>
          </model></sbml>'''
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "test.xml"
            path.write_text(source)
            self.assertTrue(inspect_sbml_units(path)["concentrations_are_nM"])
            self.assertTrue(inspect_sbml_units(path)["time_is_seconds"])
            path.write_text(source.replace('scale="-9"', 'scale="-6"'))
            self.assertFalse(inspect_sbml_units(path)["concentrations_are_nM"])

    def test_published_protocol_requires_the_documented_default_state_preparation(self):
        source = '''STIMligs = [1.0, 0.0, 0.005, 0.0, 0.0, 0.0, 0.0]
STIMligs_id = ['E', 'H', 'HGF', 'P', 'F', 'I', 'INS']
th = 72
fnameInput2 = 'SPARCEDo4a_v1'
th2 = 72*3600
model2.setTimepoints(np.linspace(0, th2, 1000))
spIn_o4a = np.array(model_module2.getModel().getInitialStates())
for s,sp in enumerate(STIMligs_id):
    spIn_o4a[species_all2.index(sp)] = STIMligs[s]
model2.setInitialStates(spIn_o4a)
'''
        notebook = {"cells": [{"cell_type": "code", "source": source.splitlines(keepends=True)}]}
        protocol = upstream_test_protocol(notebook)
        self.assertEqual(protocol["duration_hours"], 72)
        self.assertEqual(protocol["ligand_concentrations_nM"]["HGF"], 0.005)
        notebook["cells"][0]["source"] = source.replace("getInitialStates()", "getFinalStates()")
        with self.assertRaisesRegex(ValueError, "initialization"):
            upstream_test_protocol(notebook)


if __name__ == "__main__":
    unittest.main()
