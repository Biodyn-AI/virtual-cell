"""Synthetic event-contract guards; no RoadRunner import or native call."""
import ast
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pancreas_event_contract', ROOT/'scripts/run_pancreas_event_contract_v2.py')
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


def synthetic_trace(zero=3., switch=10.):
    t = contract.GRID
    glucose = np.where(t < 60, 3., 10.)
    glucose[0] = zero; glucose[np.flatnonzero(t == 60)[0]] = switch
    integral = 3*np.minimum(t, 60) + 10*np.maximum(t-60, 0)
    return np.column_stack((t, glucose, integral))


class EventContractTests(unittest.TestCase):
    def test_native_clock_uses_declared_executable_model_accessor(self):
        # No native object: inspect the exact observation expression and run it
        # against a fake that deliberately has no RoadRunner.time attribute.
        tree = ast.parse((ROOT/'scripts/run_pancreas_event_contract_v2.py').read_text())
        observations = next(node.value for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'observations' for t in node.targets))
        clock = next(value for key, value in zip(observations.keys, observations.values)
                     if isinstance(key, ast.Constant) and key.value == 'engine_time_before')
        self.assertEqual(ast.dump(clock), ast.dump(ast.parse('float(engine.model.getTime())', mode='eval').body))
        class Model:
            def getTime(self): return 7.0
        class Engine:
            model = Model()
        self.assertEqual(eval(compile(ast.Expression(clock), '<clock fixture>', 'eval'), {'engine': Engine()}), 7.)

    def test_exact_source_like_event_flags_and_controls(self):
        ns = {'s': 'http://www.sbml.org/sbml/level3/version2/core'}
        model = ET.fromstring(contract.TOY_XML).find('s:model', ns)
        events = model.findall('s:listOfEvents/s:event', ns)
        self.assertEqual(len(events), 2)
        for event in events:
            self.assertEqual(event.attrib['useValuesFromTriggerTime'], 'true')
            self.assertEqual(event.find('s:trigger', ns).attrib, {'initialValue': 'false', 'persistent': 'true'})
        self.assertIn('presim_duration', contract.TOY_XML)
        self.assertIn('initialConcentration="2.8"', contract.TOY_XML)
        self.assertIn('id="sim_glc_ext" value="10"', contract.TOY_XML)

    def test_endpoint_conventions_are_classified_not_assumed(self):
        for zero in (2.8, 3.):
            for switch in (3., 10.):
                with self.subTest(zero=zero, switch=switch):
                    checked = contract.assess(synthetic_trace(zero, switch))
                    self.assertEqual(checked['t0_glucose'], zero)
                    self.assertEqual(checked['t60_glucose'], switch)

    def test_wrong_postevent_or_integral_is_rejected(self):
        for row, column in [(1, 1), (6, 1), (5, 2)]:
            bad = synthetic_trace(); bad[row, column] += 1
            with self.subTest(row=row, column=column), self.assertRaises(ValueError): contract.assess(bad)

    def test_shape_grid_and_finite_guards(self):
        for change in ('shape', 'time', 'nan', 'zero', 'switch'):
            bad = synthetic_trace()
            if change == 'shape': bad = bad[:, :2]
            elif change == 'time': bad[1, 0] += .1
            elif change == 'nan': bad[-1, -1] = np.nan
            elif change == 'zero': bad[0, 1] = 2.9
            else: bad[4, 1] = 9
            with self.subTest(change=change), self.assertRaises(ValueError): contract.assess(bad)

    def test_frozen_exact_plan_only(self):
        plan = contract.controls('FROZEN_ROOT_REVIEWED')
        contract.require_frozen(plan)
        for key, value in [('status', 'DRAFT'), ('schema', 'other'), ('grid', [0, 120]), ('limits', {})]:
            bad = copy.deepcopy(plan); bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): contract.require_frozen(bad)

    def test_budget_reserves_both_complete_allowances(self):
        gib = 1024**3
        contract.check_budget(100, 2*gib, 7*gib, 100, 100)
        for args in [(gib-2*1024**2-100000, 2*gib, 7*gib, 0, 0),
                     (100, gib+2*1024**2+100000, 7*gib, 0, 0),
                     (100, 2*gib, 5*gib, 0, 0), (100, 2*gib, 7*gib, 131073, 0),
                     (100, 2*gib, 7*gib, 0, 65537)]:
            with self.subTest(args=args), self.assertRaises(ValueError): contract.check_budget(*args)

    def test_raw_is_small_and_fresh_directory_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'job'; contract.fresh_directory(path)
            contract.save_raw(path, synthetic_trace(), {'before_simulation': 2.8})
            self.assertLess(sum(p.stat().st_size for p in path.iterdir()), 4096)
            with self.assertRaises(FileExistsError): contract.fresh_directory(path)
            link = Path(directory)/'link'; link.symlink_to(Path(directory)/'missing')
            with self.assertRaises(FileExistsError): contract.fresh_directory(link)


if __name__ == '__main__': unittest.main()
