"""Metadata admission tests; these never import a candidate runtime package."""
import io
from pathlib import Path
import sys
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vhcell.ampk_runtime_metadata import (
    assert_metadata_request, check_closure, summarize_directory, stage_footprint,
    read_core_metadata,
)


class MetadataAdmission(unittest.TestCase):
    def directory(self, files):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name, body in files:
                archive.writestr(name, body)
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
            return archive.infolist()

    def test_member_counts_are_uncompressed_and_compressed_separately(self):
        entries = self.directory([('toy/__init__.py', 'x' * 300),
                                  ('toy-1.dist-info/METADATA', 'Name: toy\nVersion: 1\n'),
                                  ('toy-1.dist-info/LICENSE', 'MIT')])
        summary = summarize_directory(entries)
        self.assertEqual(summary['expanded_bytes'], 324)
        self.assertLess(summary['compressed_member_bytes'], 324)
        self.assertEqual(summary['license_paths'], ['toy-1.dist-info/LICENSE'])

    def test_unsafe_or_duplicate_paths_are_rejected(self):
        for name in ['../escape', '/absolute', 'a\\b']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                summarize_directory(self.directory([(name, '')]))
        entry = self.directory([('same', '')])[0]
        with self.assertRaises(ValueError):
            summarize_directory([entry, entry])

    def test_symlinks_encryption_and_unknown_compression_are_rejected(self):
        for attribute, value in [('external_attr', 0o120777 << 16),
                                 ('flag_bits', 1), ('compress_type', 99)]:
            entry = self.directory([('safe', '')])[0]
            setattr(entry, attribute, value)
            with self.subTest(attribute=attribute), self.assertRaises(ValueError):
                summarize_directory([entry])

    def test_archive_expansion_admission_and_path_hooks(self):
        entry = self.directory([('hook.pth', '')])[0]
        self.assertEqual(summarize_directory([entry])['pth_files'], ['hook.pth'])
        entry.file_size = 768 * 1024**2 + 1
        with self.assertRaises(ValueError):
            summarize_directory([entry])

    def test_encoded_license_header_is_metadata_not_a_sliceable_string(self):
        body = (b'Name: toy\nVersion: 1\nLicense: =?utf-8?q?Copyright_=C2=A9?=\n'
                b'Requires-Dist: numpy>=1.26\n')
        entry = self.directory([('toy-1.dist-info/METADATA', body)])[0]
        metadata = read_core_metadata(body, entry, 'toy', '1')
        self.assertEqual(metadata['requires'], ['numpy>=1.26'])
        self.assertIsInstance(metadata['license_summary'], str)
        with self.assertRaises(ValueError):
            read_core_metadata(body + b'changed', entry, 'toy', '1')

    def test_exact_cpu_default_dependency_closure(self):
        packages = {'jax': {'version': '0.6.2'}, 'jaxlib': {'version': '0.6.2'}}
        check_closure(packages, [('jax', 'jaxlib', '>=0.6.2,<=0.6.2')])
        with self.assertRaises(ValueError):
            check_closure(packages, [('jax', 'jaxlib', '>=0.7')])
        with self.assertRaises(ValueError):
            check_closure(packages, [('jax', 'missing', '')])

    def test_peak_stage_counts_archive_and_expanded_and_reserves(self):
        footprint = stage_footprint([{'archive_bytes': 10, 'expanded_bytes': 30},
                                     {'archive_bytes': 0, 'expanded_bytes': 0}], 20, 40)
        self.assertEqual(footprint['peak_new_private_bytes'], 100)
        with self.assertRaises(ValueError):
            stage_footprint([{'archive_bytes': 768 * 1024**2, 'expanded_bytes': 1}], 0, 0)

    def test_only_metadata_endpoints_and_explicit_ranges(self):
        assert_metadata_request('https://pypi.org/pypi/jax/0.6.2/json', None)
        assert_metadata_request('https://files.pythonhosted.org/x/a.whl.metadata', None)
        assert_metadata_request('https://files.pythonhosted.org/x/a.whl', (10, 20, 100))
        for url, interval in [('https://files.pythonhosted.org/x/a.whl', None),
                              ('https://example.org/a.whl.metadata', None),
                              ('http://pypi.org/pypi/jax/0.6.2/json', None),
                              ('https://files.pythonhosted.org/x/a.whl', (0, 100, 100))]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                assert_metadata_request(url, interval)


if __name__ == '__main__':
    unittest.main()
