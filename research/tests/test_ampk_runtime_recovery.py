"""Pure fixtures: recovery never imports a recovered dependency."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('ampk_recovery', ROOT / 'scripts/recover_ampk_runtime.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
import launch_ampk_runtime_recovery as launcher


class RecoveryControls(unittest.TestCase):
    def plan(self):
        return dict(recovery.LIMITS, schema=recovery.SCHEMA,
                    status='FROZEN_ROOT_REVIEWED', input_sha256={})

    def test_exact_schema_and_limits(self):
        plan = self.plan()
        recovery.require_plan(plan, 'a', 'a')
        for field, value in [('schema', 'old'), ('status', 'DRAFT'),
                             ('payload_body_bytes', 1), ('automatic_retries', 1),
                             ('candidate_import_install_or_model_call', True)]:
            with self.subTest(field=field):
                altered = dict(plan, **{field: value})
                with self.assertRaises(ValueError): recovery.require_plan(altered, 'a', 'a')
        with self.assertRaises(ValueError): recovery.require_plan(plan, 'a', 'b')

    def test_full_input_set_required(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); (root / 'x').write_text('bytes')
            pins = {'x': recovery.digest(root / 'x')}
            recovery.authenticate_inputs(root, pins, {'x'})
            for wrong in [{}, dict(pins, y='0' * 64), {'x': '0' * 64}]:
                with self.assertRaises(ValueError): recovery.authenticate_inputs(root, wrong, {'x'})

    def test_cache_modes_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); root.chmod(0o700)
            file = root / 'bytes'; file.write_bytes(b'abc'); file.chmod(0o600)
            logical, allocated = recovery.cache_usage(root)
            self.assertEqual(logical, 3); self.assertGreaterEqual(allocated, 3)
            (root / 'link').symlink_to(file)
            with self.assertRaises(ValueError): recovery.cache_usage(root)

    def test_cache_rejects_unowned_or_broad_permissions(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); root.chmod(0o755)
            with self.assertRaises(ValueError): recovery.cache_usage(root)

    def test_predict_remaining_entire_joint_cache(self):
        args = dict(project=100, free=3*recovery.GIB, logical=100,
                    allocated=4096, memory=7*recovery.GIB)
        recovery.check_resources(**args)
        for field, value in [('project', recovery.GIB), ('free', recovery.GIB),
                             ('logical', recovery.CACHE_CAP+1),
                             ('allocated', recovery.CACHE_CAP+1),
                             ('memory', 6*recovery.GIB-1)]:
            with self.subTest(field=field):
                with self.assertRaises(RuntimeError): recovery.check_resources(**dict(args, **{field:value}))
        # Current free can exceed the floor while failing after reserving future runtime bytes.
        with self.assertRaises(RuntimeError):
            recovery.check_resources(**dict(args, free=recovery.GIB+recovery.CACHE_CAP-1))

    def test_archive_descriptors_are_immutable_not_cache_bootstrapped(self):
        previous = {'passed': True, 'received_bytes': 98275747,
                    'artifacts': [{'name':'toy', 'archive':{'bytes':3,'SHA256':'a'*64},
                                   'record':{}, 'notices':[]}]}
        artifacts = [{'name':'toy', 'bytes':3, 'SHA256':'a'*64}]
        recovery.check_previous(artifacts, previous)
        for key,value in [('bytes',4), ('SHA256','b'*64), ('name','other')]:
            altered = copy.deepcopy(artifacts); altered[0][key]=value
            with self.assertRaises(ValueError): recovery.check_previous(altered, previous)
        previous['passed']=False
        with self.assertRaises(ValueError): recovery.check_previous(artifacts, previous)

    def test_license_body_exact_old_hash(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); (root/'LICENSE').write_bytes(b'notice')
            notice={'path':'LICENSE','bytes':6,'sha256':hashlib.sha256(b'notice').hexdigest()}
            recovery.verify_notices(root,[notice])
            (root/'LICENSE').write_bytes(b'NOTICE')
            with self.assertRaises(ValueError): recovery.verify_notices(root,[notice])

    def test_notice_path_cannot_escape(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(ValueError):
                recovery.verify_notices(Path(name),[{'path':'../x','bytes':1,'sha256':'0'*64}])

    def test_once_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'runtime'
            recovery.require_fresh([path]); path.mkdir()
            with self.assertRaises(ValueError): recovery.require_fresh([path])
            path.rmdir(); path.symlink_to(Path(name)/'missing')
            with self.assertRaises(ValueError): recovery.require_fresh([path])

    def test_failure_receipt_survives_post_resource_failure(self):
        with patch.object(recovery,'resources',side_effect=RuntimeError('floor')):
            snapshot,failure=recovery.post_resources()
        self.assertEqual(failure,{'type':'RuntimeError','message':'floor'})
        self.assertEqual(snapshot['guard_error'],failure)

    def test_existing_original_receipt_matches_all_ten_artifacts(self):
        old=json.loads((ROOT/recovery.OLD_PROTOCOL).read_text())
        summary=ROOT/recovery.OLD_SUMMARY
        if not summary.exists():summary=ROOT/'results/ampk_cpu_runtime_stage_v1.json'
        self.assertEqual(recovery.digest(summary),'17cfb0307a9a051cc292df2a965184f18ce591b96e4850769201b39d5c45aba2')
        prior=json.loads(summary.read_text())
        recovery.check_previous(old['artifacts'],prior)
        self.assertEqual(len(old['artifacts']),10)
        self.assertEqual(sum(row['bytes'] for row in old['artifacts']),98275747)
        self.assertEqual(sum(row['expanded_bytes'] for row in old['artifacts']),367456856)

    def test_phase_forecast_replaces_future_receipt_allowance(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);(root/'existing').write_bytes(b'abc')
            self.assertEqual(launcher.phase_forecast(root,{'existing','future'},{'future':10}),(3,13))
            (root/'future').write_bytes(b'five!')
            self.assertEqual(launcher.phase_forecast(root,{'existing','future'},{'future':10}),(8,8))
            with self.assertRaises(ValueError):launcher.phase_forecast(root,{'existing'},{'other':1})


if __name__ == '__main__': unittest.main()
