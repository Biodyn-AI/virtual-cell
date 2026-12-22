"""Synthetic guard tests; never import RoadRunner or evaluate the source."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('sonntag_baseline', ROOT / 'scripts/run_sonntag_baseline_v1.py')
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


def source_profile():
    audit = json.loads((ROOT / 'results/sonntag_static_readiness_v1.json').read_text())
    return {'species': [s['id'] for s in audit['species']],
            'initials': {s['id']: s['initial_concentration'] for s in audit['species']},
            'boundary': [s['id'] for s in audit['species'] if s['boundary']],
            'reactions': ['reaction_' + str(i) for i in range(1, 27)],
            'rules': audit['assignment_formulas'],
            'parameters': {p['id']: p['value'] for p in audit['global_parameters']}}


def synthetic_trace(profile):
    values = [profile['initials'][sid] for sid in profile['species']]
    return np.column_stack((baseline.GRID, np.tile(values, (len(baseline.GRID), 1)),
                            np.zeros((len(baseline.GRID), 26))))


class BaselineTests(unittest.TestCase):
    def test_draft_schema_and_exact_controls(self):
        plan = {'schema': baseline.SCHEMA, 'status': 'FROZEN_ROOT_REVIEWED',
                'grid': baseline.GRID.tolist(), 'criteria': baseline.CRITERIA,
                'limits': baseline.LIMITS, 'code_phase_files': baseline.CODE_PHASE_FILES}
        baseline.require_frozen(plan)
        for key, value in [('status', 'DRAFT'), ('schema', 'other'), ('grid', [0, 1]),
                           ('criteria', {}), ('limits', {}), ('code_phase_files', [])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = copy.deepcopy(plan); changed[key] = value
                baseline.require_frozen(changed)

    def test_structural_t0_rules_and_scales(self):
        profile = source_profile()
        baseline.check_initial_assignments(profile)
        for kind in ['input', 'scale', 'initial', 'observable']:
            changed = copy.deepcopy(profile)
            if kind == 'input': changed['rules']['Insulin'] = 'piecewise(10, time < 0, 0)'
            if kind == 'scale': changed['parameters']['scale_AMPK_pT172_obs'] = 2
            if kind == 'initial': changed['initials']['AMPK_pT172_obs'] = 1
            if kind == 'observable': changed['rules']['AMPK_pT172_obs'] = 'AMPK'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                baseline.check_initial_assignments(changed)

    def test_initial_row_and_all_assignment_values(self):
        profile = source_profile(); trace = synthetic_trace(profile)
        self.assertEqual(baseline.assess_trace(trace, profile)['assignment_max_absolute_error'], 0)
        for row, sid in [(0, 'AMPK'), (3, 'AMPK_pT172_obs'), (4, 'Amino_Acids')]:
            changed = trace.copy(); changed[row, 1 + profile['species'].index(sid)] += 1
            with self.subTest(row=row, sid=sid), self.assertRaises(ValueError):
                baseline.assess_trace(changed, profile)

    def test_shape_grid_finiteness_and_nonnegativity(self):
        profile = source_profile(); trace = synthetic_trace(profile)
        bad = [trace[:, :-1], trace.copy(), trace.copy(), trace.copy()]
        bad[1][1, 0] += .1; bad[2][2, -1] = np.nan
        bad[3][3, 1] = -1
        for changed in bad:
            with self.subTest(shape=changed.shape), self.assertRaises(ValueError):
                baseline.assess_trace(changed, profile)

    def test_formal_pool_drift_is_not_hidden(self):
        profile = source_profile(); trace = synthetic_trace(profile)
        trace[2, 1 + profile['species'].index('IR_beta')] += .1
        with self.assertRaises(ValueError): baseline.assess_trace(trace, profile)

    def test_convergence_preserves_independent_rate_check(self):
        profile = source_profile(); a = synthetic_trace(profile)
        baseline.compare(a, a.copy())
        for column in (1, 40):
            b = a.copy(); b[5, column] += 1
            with self.subTest(column=column), self.assertRaises(ValueError): baseline.compare(a, b)

    def test_exact_pool_stoichiometry_guard(self):
        rows = [{'reactants': [('AMPK', 1)], 'products': [('AMPK_pT172', 1)]}]
        baseline.check_pools(rows)
        rows[0]['products'][0] = ('AMPK_pT172', 2)
        with self.assertRaises(ValueError): baseline.check_pools(rows)

    def test_raw_byte_bound_and_safe_fresh_directory(self):
        profile = source_profile(); trace = synthetic_trace(profile)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'raw'
            baseline.fresh_directory(p)
            baseline.save_trace(p / 'standard.npz', trace, profile)
            baseline.save_trace(p / 'tight.npz', trace, profile)
            self.assertLess(sum(x.stat().st_size for x in p.iterdir()), baseline.LIMITS['raw_bytes'])
            with self.assertRaises(FileExistsError): baseline.fresh_directory(p)
            link = Path(directory) / 'link'; link.symlink_to(Path(directory) / 'missing')
            with self.assertRaises(FileExistsError): baseline.fresh_directory(link)

    def test_rss_parser_is_not_virtual_memory(self):
        self.assertEqual(baseline.parse_rss('VmSize:\t900000 kB\nVmRSS:\t42 kB\n'), 42 * 1024)
        self.assertIsNone(baseline.parse_rss('Name:\ttest\n'))

    def test_reserves_entire_remaining_code_and_raw_phase(self):
        gib = 1024**3
        baseline.check_budget(100, 2*gib, 7*gib, 1000, 1000)
        for args in [(100, 2*gib, 7*gib, 131073, 0), (100, 2*gib, 7*gib, 0, 65537),
                     (gib-2*1024**2-100000, 2*gib, 7*gib, 0, 0),
                     (100, gib+2*1024**2+100000, 7*gib, 0, 0),
                     (100, 2*gib, 5*gib, 0, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError): baseline.check_budget(*args)

    def test_rss_inventory_includes_controller_and_owned_descendants(self):
        from unittest.mock import patch
        with patch.object(baseline, 'parse_rss', return_value=100), patch.object(Path, 'read_text', return_value=''):
            self.assertEqual(baseline.aggregate_rss([{'pid': 2000000}]), 200)
            self.assertEqual(baseline.aggregate_rss([{'pid': __import__('os').getpid()}]), 100)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Reviewed pidfd supervisor is Linux-only')
    def test_reused_supervisor_cleans_its_synthetic_child(self):
        with tempfile.TemporaryDirectory() as directory:
            supervisor = baseline.load_supervisor()
            result = supervisor.supervised([sys.executable, '-c', 'import time; time.sleep(2)'],
                                           Path(directory)/'log', wall_seconds=.03, grace_seconds=.05)
            self.assertFalse(result['passed'])
            self.assertEqual(result['owned_descendants_remaining_at_exit'], [])

    def test_worker_paths_reject_missing_or_retained_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'worker'
            with self.assertRaises(ValueError): baseline.require_worker_directory(p)
            p.mkdir(mode=0o700); baseline.require_worker_directory(p)
            (p/'standard.npz').write_bytes(b'old')
            with self.assertRaises(ValueError): baseline.require_worker_directory(p)


if __name__ == '__main__': unittest.main()
