"""No network or upstream binary execution: archive and byte-limit controls."""
import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('lm_inspection', Path(__file__).resolve().parents[1] / 'scripts/inspect_lm_cpu_prebuilt.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ArchiveControls(unittest.TestCase):
    def test_paths_and_special_members(self):
        for name in ['/tmp/x', '../x', 'a/../../x', 'a\\x', 'x\0y']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                MODULE.validate_member(tarfile.TarInfo(name))
        for kind in [tarfile.CHRTYPE, tarfile.BLKTYPE, tarfile.FIFOTYPE]:
            item = tarfile.TarInfo('x'); item.type = kind
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                MODULE.validate_member(item)

    def test_links_are_metadata_only_and_cannot_escape(self):
        item = tarfile.TarInfo('root/bin/link'); item.type = tarfile.SYMTYPE
        item.linkname = '../lib/real'
        self.assertEqual(MODULE.validate_member(item), 'symlink_not_extracted')
        for target in ['/etc/passwd', '../../../escape']:
            item.linkname = target
            with self.subTest(target=target), self.assertRaises(ValueError):
                MODULE.validate_member(item)

    def test_individual_size_and_sparse_guards(self):
        item = tarfile.TarInfo('root/large'); item.size = MODULE.PER_FILE_BYTES + 1
        with self.assertRaises(ValueError): MODULE.validate_member(item)
        item.size = 4; item.sparse = [(0, 4)]
        with self.assertRaises(ValueError): MODULE.validate_member(item)

    def test_exact_download_length_and_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'download'
            receipt = MODULE.copy_exact(io.BytesIO(b'abc'), output, 3, lambda n: None)
            self.assertEqual(receipt['bytes'], 3)
            self.assertEqual(receipt['SHA256'], 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
        for body in [b'ab', b'abcd']:
            with tempfile.TemporaryDirectory() as folder, self.subTest(body=body), self.assertRaises(ValueError):
                MODULE.copy_exact(io.BytesIO(body), Path(folder) / 'download', 3, lambda n: None)

    def test_expanded_byte_limit(self):
        reader = MODULE.ExpandedReader(io.BytesIO(b'abcdefgh'), 5)
        self.assertEqual(reader.read(3), b'abc')
        with self.assertRaises(ValueError): reader.read(5)

    def test_only_selected_regular_elf_files_are_copied(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); archive = root / 'fixture.tar.gz'
            with tarfile.open(archive, 'w:gz') as target:
                for name, body in [('root/lib/_lm.so', b'\x7fELFtest'), ('root/Data/unopened.txt', b'secret-outcome'), ('root/bin/lm', b'not-elf')]:
                    item = tarfile.TarInfo(name); item.size = len(body); target.addfile(item, io.BytesIO(body))
                item = tarfile.TarInfo('root/lib/alias.so'); item.type = tarfile.SYMTYPE; item.linkname = '_lm.so'; target.addfile(item)
            before = set(root.iterdir())
            receipt = MODULE.scan_archive(archive, root, lambda n: None)
            self.assertEqual(receipt['member_count'], 4)
            self.assertEqual([x['archive_path'] for x in receipt['selected_ELF']], ['root/lib/_lm.so'])
            self.assertEqual((root / receipt['selected_ELF'][0]['private_path']).read_bytes(), b'\x7fELFtest')
            self.assertFalse((root / 'root').exists())
            self.assertFalse((root / 'Data').exists())

    def test_guard_failure_prevents_a_write(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'download'
            def reject(n): raise RuntimeError('budget')
            with self.assertRaises(RuntimeError): MODULE.copy_exact(io.BytesIO(b'abc'), output, 3, reject)
            self.assertFalse(output.exists())

    def test_duplicate_payload_names_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); archive = root / 'fixture.tar.gz'
            with tarfile.open(archive, 'w:gz') as target:
                for name in ['root/lib/_lm.so', './root/lib/_lm.so']:
                    item = tarfile.TarInfo(name); item.size = 4
                    target.addfile(item, io.BytesIO(b'\x7fELF'))
            with self.assertRaises(ValueError): MODULE.scan_archive(archive, root, lambda n: None)

    def test_only_trusted_inspectors_allowed(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            MODULE.trusted_inspection(['/tmp/untrusted-binary'], Path(folder) / 'output', lambda n: None)

    def test_needed_and_python_init_parsing(self):
        dynamic = ' 0x0001 (NEEDED) Shared library: [libpython2.7.so.1.0]\n 0x0001 (NEEDED) Shared library: [libhdf5.so.8]\n'
        symbols = '0000 T init_lm\n0000 T _ZN2lm3cme15GillespieDSolver14hookSimulationEd\n'
        parsed = MODULE.classify_metadata(dynamic, symbols, complete=True)
        self.assertEqual(parsed['NEEDED'], ['libpython2.7.so.1.0', 'libhdf5.so.8'])
        self.assertEqual(parsed['Python_initializers'], ['init_lm'])
        self.assertTrue(parsed['hook_symbol_observed'])
        self.assertEqual(parsed['Python3_11_compatibility'], 'incompatible_python2_initializer')
        partial = MODULE.classify_metadata('', '', complete=False)
        self.assertIsNone(partial['hook_symbol_observed'])
        self.assertEqual(partial['Python3_11_compatibility'], 'unresolved')


if __name__ == '__main__': unittest.main()
