"""Synthetic guards for the native pancreatic reference; no native calls."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pancreas_baseline', ROOT/'scripts/run_pancreas_baseline_v1.py')
baseline = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(baseline)


def synthetic_trace(profile, dose):
    values = np.zeros((len(baseline.GRID), 66)); values[:, 0] = baseline.GRID
    for i, sid in enumerate(profile['species']): values[:, 1+i] = profile['initials'][sid]
    c = {sid: values[:, 1+i] for i, sid in enumerate(profile['species'])}
    c['glc_ext'][:] = np.where(baseline.GRID < 60, 3., dose)
    a = {sid: values[:, 47+i] for i, sid in enumerate(profile['assignments'])}
    a['atp_adp'][:] = c['atp']+c['adp']
    for sid, factor in [('ext', 1000), ('cyto', .95), ('mito', .05)]: a[sid][:] = factor*profile['cell_volume_nl']
    return values


class PancreasReferenceTests(unittest.TestCase):
    def setUp(self): self.profile = baseline.source_profile()

    def test_concentration_selectors_and_exact_native_ownership(self):
        names = baseline.selections(self.profile)
        self.assertEqual(len(names), 66)
        for sid in ('nad', 'nadh', 'phos'):
            self.assertEqual(names[47+self.profile['assignments'].index(sid)], '['+sid+']')
        self.assertEqual(names[47+self.profile['assignments'].index('cyto')], 'cyto')
        self.assertEqual(self.profile['adenylate_coefficients'], {'ATP_ADP_CHANGE': 1.})

    def test_event_t0_and_exact_switch_are_not_declared_glucose(self):
        for dose in (3., 10.): baseline.assess(synthetic_trace(self.profile, dose), self.profile, dose)
        for row, g in [(0, 2.8), (12, 3.)]:
            bad = synthetic_trace(self.profile, 10.)
            bad[row, 1+self.profile['species'].index('glc_ext')] = g
            with self.subTest(row=row), self.assertRaises(ValueError): baseline.assess(bad, self.profile, 10.)

    def test_initial_states_positive_adp_and_active_volume_guards(self):
        for row, offset in [(0, 1+self.profile['species'].index('atp')),
                            (4, 1+self.profile['species'].index('adp')),
                            (4, 47+self.profile['assignments'].index('cyto'))]:
            bad = synthetic_trace(self.profile, 10.); bad[row, offset] = 0
            with self.subTest(row=row, offset=offset), self.assertRaises(ValueError): baseline.assess(bad, self.profile, 10.)

    def test_amount_rate_identity_and_signed_flux_are_literal(self):
        a = synthetic_trace(self.profile, 3.)
        k = self.profile['reactions'].index('ATP_ADP_CHANGE'); j = self.profile['assignments'].index('datp_dt')
        a[:, 26+k] = -.001; a[:, 47+j] = -.001
        baseline.assess(a, self.profile, 3.)  # Negative signed source is legal.
        a[3, 47+j] = 0
        with self.assertRaises(ValueError): baseline.assess(a, self.profile, 3.)

    def test_shape_finite_and_three_independent_convergence_groups(self):
        a = synthetic_trace(self.profile, 3.)
        for column in (1, 26, 47):
            b = a.copy(); b[3, column] += 1
            with self.subTest(column=column), self.assertRaises(ValueError): baseline.compare(a, b)
        for bad in (a[:, :-1], np.full(a.shape, np.nan)):
            with self.assertRaises(ValueError): baseline.assess(bad, self.profile, 3.)

    def test_only_registered_input_changes_are_admitted(self):
        initial = {'presim_glc_ext': 3., 'sim_glc_ext': 3., 'K': 1.}
        altered = dict(initial, sim_glc_ext=10.)
        baseline.check_input_change(initial, altered, 10.)
        for field in ('presim_glc_ext', 'K'):
            bad = dict(altered); bad[field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError): baseline.check_input_change(initial, bad, 10.)

    def test_frozen_plan_and_accepted_toy_required(self):
        plan = baseline.controls('FROZEN_ROOT_REVIEWED', self.profile); baseline.require_frozen(plan)
        for key in ('schema', 'status', 'grid', 'criteria', 'profile'):
            bad = copy.deepcopy(plan); bad[key] = None
            with self.subTest(key=key), self.assertRaises(ValueError): baseline.require_frozen(bad)
        good = {'passed': True, 'checks': {'t0_glucose': 3., 't60_glucose': 10.}}
        baseline.check_toy(good)
        for changed in ({'passed': False}, {'passed': True, 'checks': {'t0_glucose': 2.8, 't60_glucose': 10.}}):
            with self.assertRaises(ValueError): baseline.check_toy(changed)

    def test_four_raw_arrays_fit_after_toy_and_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            for i in range(4):
                baseline.save_trace(Path(directory)/(str(i)+'.npz'), synthetic_trace(self.profile, 3.))
            self.assertLess(sum(p.stat().st_size for p in Path(directory).iterdir())+7603, 65536)


if __name__ == '__main__': unittest.main()
