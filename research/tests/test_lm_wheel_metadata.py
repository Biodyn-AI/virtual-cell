"""Metadata-only wheel inspection controls; no network or package installation."""
import importlib.util
import io
from pathlib import Path
import struct
import unittest
import zipfile

SPEC = importlib.util.spec_from_file_location('wheel_metadata', Path(__file__).resolve().parents[1] / 'scripts/plan_lm_python_wheels.py')
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


class WheelMetadataControls(unittest.TestCase):
    def wheel(self, names=None):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as target:
            for name, body in (names or [('pkg/__init__.py', b'not executed'), ('pkg-1.dist-info/METADATA', b'Name: pkg\nVersion: 1\n')]):
                target.writestr(name, body)
        return buffer.getvalue()

    def test_metadata_only_view_returns_exact_central_directory(self):
        blob = self.wheel(); start, length, count = MODULE.footer_fields(blob[-22:], len(blob))
        entries = MODULE.directory_entries(blob[-22:], blob[start:start+length], len(blob))
        self.assertEqual(count, 2)
        self.assertEqual([x.filename for x in entries], ['pkg/__init__.py', 'pkg-1.dist-info/METADATA'])
        self.assertEqual(sum(x.file_size for x in entries), len(b'not executed')+len(b'Name: pkg\nVersion: 1\n'))

    def test_metadata_view_forbids_member_payload_reads(self):
        blob = self.wheel(); start, length, _ = MODULE.footer_fields(blob[-22:], len(blob))
        view = MODULE.MetadataView(len(blob), [(start, blob[start:start+length]), (len(blob)-22, blob[-22:])])
        view.seek(0)
        with self.assertRaises(ValueError): view.read(4)

    def test_footer_rejects_comment_zip64_and_invalid_extent(self):
        footer = bytearray(self.wheel()[-22:])
        for offset, value, fmt in [(20, 1, '<H'), (12, 0xffffffff, '<I'), (16, 0xffffffff, '<I')]:
            changed = bytearray(footer); struct.pack_into(fmt, changed, offset, value)
            with self.subTest(offset=offset), self.assertRaises(ValueError): MODULE.footer_fields(bytes(changed), 1000)
        with self.assertRaises(ValueError): MODULE.footer_fields(b'x'*22, 1000)

    def test_unsafe_member_paths_rejected(self):
        for name in ['../escape', '/absolute', 'pkg\\unsafe.py']:
            blob = self.wheel([(name, b'x')]); start, length, _ = MODULE.footer_fields(blob[-22:], len(blob))
            with self.subTest(name=name), self.assertRaises(ValueError): MODULE.directory_entries(blob[-22:], blob[start:start+length], len(blob))

    def test_exact_metadata_crc_and_identity(self):
        body = b'Metadata-Version: 2.1\nName: pkg\nVersion: 1\nRequires-Dist: numpy>=1\n'
        entry = zipfile.ZipInfo('pkg-1.dist-info/METADATA'); entry.file_size = len(body)
        import zlib
        entry.CRC = zlib.crc32(body) & 0xffffffff
        parsed = MODULE.verify_core_metadata(body, entry, 'pkg', '1')
        self.assertEqual(parsed['requires'], ['numpy>=1'])
        for changed in [body+b'x', body.replace(b'pkg', b'bad')]:
            with self.assertRaises(ValueError): MODULE.verify_core_metadata(changed, entry, 'pkg', '1')

    def test_whole_wheel_body_get_is_forbidden(self):
        with self.assertRaises(ValueError): MODULE.allowed_request('https://files.pythonhosted.org/p/pkg.whl', None)
        MODULE.allowed_request('https://files.pythonhosted.org/p/pkg.whl', {'Range': 'bytes=10-20'})
        with self.assertRaises(ValueError): MODULE.allowed_request('https://untrusted.invalid/pkg.whl.metadata', None)


if __name__ == '__main__': unittest.main()
