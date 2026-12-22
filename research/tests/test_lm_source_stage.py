"""Pure source-byte/path controls; no network, build or package acquisition."""
import base64
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('source_stage', Path(__file__).resolve().parents[1] / 'scripts/stage_lm_sources.py')
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


class SourceStaging(unittest.TestCase):
    def fixture(self, root, body=b'hello'):
        sha = hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
        row = ['src/a.cpp', len(body), sha, '100644']
        return {'src/a.cpp': row}, {'path': 'src/a.cpp', 'content_base64': base64.b64encode(body).decode()}

    def test_exact_blob_and_exclusive_nonexecutable_write(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); expected, record = self.fixture(root)
            value = MODULE.stage(record, expected, root, lambda n: None)
            self.assertEqual((root / 'src/a.cpp').read_bytes(), b'hello')
            self.assertEqual((root / 'src/a.cpp').stat().st_mode & 0o777, 0o600)
            self.assertEqual(value['bytes'], 5)
            with self.assertRaises(FileExistsError): MODULE.stage(record, expected, root, lambda n: None)

    def test_changed_bytes_and_unselected_paths_fail_before_write(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); expected, record = self.fixture(root)
            for changed in [{**record, 'content_base64': base64.b64encode(b'HELLO').decode()},
                            {**record, 'path': 'src/other.cpp'}, {**record, 'content_base64': '!'}]:
                with self.subTest(changed=changed), self.assertRaises(ValueError): MODULE.stage(changed, expected, root, lambda n: None)
            self.assertEqual(list(root.iterdir()), [])

    def test_path_and_mode_guards(self):
        for name in ['/tmp/a', '../a', 'src/../a', 'src\\a', 'a\0b']:
            with self.subTest(name=name), self.assertRaises(ValueError): MODULE.validate_row([name, 2, 'a'*40, '100644'])
        for mode in ['120000', '160000']:
            with self.subTest(mode=mode), self.assertRaises(ValueError): MODULE.validate_row(['src/a', 2, 'a'*40, mode])

    def test_size_guard_and_bad_declared_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); expected, record = self.fixture(root)
            expected['src/a.cpp'][1] = 6
            with self.assertRaises(ValueError): MODULE.stage(record, expected, root, lambda n: None)
            expected, record = self.fixture(root)
            def reject(n): raise RuntimeError('size reserve')
            with self.assertRaises(RuntimeError): MODULE.stage(record, expected, root, reject)
            self.assertEqual(list(root.iterdir()), [])

    def test_manifest_duplicates_and_global_byte_cap(self):
        with self.assertRaises(ValueError): MODULE.validate_rows([['src/a', 1, 'a'*40, '100644']]*2)
        with self.assertRaises(ValueError): MODULE.validate_rows([['src/a', 16*1024**2+1, 'a'*40, '100644']])


if __name__ == '__main__': unittest.main()
