"""Pure source-recovery guards; no network or acquired-source imports."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'ampk_source_recovery', ROOT / 'scripts/recover_ampk_source_v1.py')


class SourceRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(cls.module)

    def test_mapping_uses_exact_original_bytes_and_separate_paths(self):
        rows = self.module.source_mapping(ROOT)
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(row['bytes'] for row in rows), 95353)
        self.assertEqual(len({row['destination_relative'] for row in rows}), 6)
        for row in rows:
            self.assertEqual(row['commit'], self.module.COMMIT)
            self.assertTrue(row['url'].startswith(self.module.BASE))
            self.assertTrue(row['original_private_path'].startswith('/run/user/1000/'))
        self.assertEqual([row['role'] for row in rows],
                         ['model', 'parameters', 'metabolism', 'utility', 'caller', 'license'])

    def test_plan_cannot_run_while_draft(self):
        with self.assertRaisesRegex(ValueError, 'FROZEN_ROOT_REVIEWED'):
            self.module.require_authorized({'status': 'DRAFT'})
        with self.assertRaisesRegex(ValueError, 'schema'):
            self.module.require_authorized({'status': 'FROZEN_ROOT_REVIEWED', 'schema': 'wrong'})

    def test_remaining_total_cache_and_memory_floors(self):
        gib, mib = 1024**3, 1024**2
        self.module.check_resources(100, gib + 512*mib + 3*mib + 1, 0, 0, 6*gib)
        with self.assertRaises(ValueError):
            self.module.check_resources(100, gib + 512*mib + 3*mib, 0, 0, 6*gib)
        self.module.check_resources(100, gib + 412*mib + 3*mib + 1,
                                    100*mib, 100*mib, 6*gib)
        with self.assertRaises(ValueError):
            self.module.check_resources(100, 3*gib, 0, 0, 6*gib-1)

    def test_redirect_rejected_without_reading_body(self):
        class Response:
            closed = False
            def read(self, *_):
                raise AssertionError('Redirect response body must not be read')
            def close(self):
                self.closed = True
        for status in (301, 302, 303, 307, 308):
            response = Response()
            handler = self.module.NoRedirect()
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, 'Redirect'):
                getattr(handler, 'http_error_' + str(status))(None, response, status, '', {})
            self.assertTrue(response.closed)

    def test_cache_usage_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'file').write_bytes(b'source')
            (root/'alias').symlink_to(root/'file')
            with self.assertRaisesRegex(ValueError, 'symlink'):
                self.module.cache_usage(root)

    def test_body_requires_both_original_hash_and_git_identity(self):
        raw = b'source bytes\n'
        import hashlib
        row = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
               'git_blob_sha1': hashlib.sha1(b'blob 13\0' + raw).hexdigest()}
        self.module.verify_body(raw, row)
        for field in ('sha256', 'git_blob_sha1'):
            corrupted = dict(row, **{field: '0' * len(row[field])})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.module.verify_body(raw, corrupted)
        with self.assertRaises(ValueError):
            self.module.verify_body(raw + b'!', row)

    def test_exclusive_private_write_has_owner_only_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'source.py'
            self.module.write_exclusive(target, b'unchanged source')
            self.assertEqual(target.read_bytes(), b'unchanged source')
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                self.module.write_exclusive(target, b'overwrite')

    def test_private_parent_rejects_mode_or_symlink_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'private'
            self.module.private_parent(target)
            self.assertEqual(target.stat().st_mode & 0o777, 0o700)
            target.chmod(0o755)
            with self.assertRaises(ValueError):
                self.module.private_parent(target)
            alias = Path(directory) / 'alias'
            alias.symlink_to(target)
            with self.assertRaises(ValueError):
                self.module.private_parent(alias)


if __name__ == '__main__':
    unittest.main()
