"""Manufactured source decoding; never access the retained paper archive."""
import hashlib
import io
from pathlib import Path
import runpy
import unittest
import zipfile

WORKER = runpy.run_path(str(Path(__file__).resolve().parents[1] /
    'scripts/inspect_elife2017_code_source_v1.py'), run_name='source_reader_fixture')


def package(name, payload):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, payload)
    return stream.getvalue()


def expected(name, payload):
    return [{'name': name, 'bytes': len(payload),
        'sha256': hashlib.sha256(payload).hexdigest()}]


class Manufactured(unittest.TestCase):
    def test_exact_text_and_literal_line_endings(self):
        payload = b'function y=f(x)\r\ny=x;\r\nend\r\n'
        observed = WORKER['inspect_members'](package('fixture.m', payload), expected('fixture.m', payload))
        self.assertEqual(observed[0]['text'].encode(), payload)
        self.assertEqual(observed[0]['line_count'], 3)

    def test_wrong_names_sizes_and_hashes_fail(self):
        payload = b'opaque source\n'
        archive = package('fixture.m', payload)
        for changed in ([{**expected('fixture.m', payload)[0], 'sha256': '0'*64}],
                [{**expected('fixture.m', payload)[0], 'bytes': len(payload)+1}],
                expected('missing.m', payload)):
            with self.assertRaises(ValueError): WORKER['inspect_members'](archive, changed)

    def test_non_utf8_and_oversize_are_not_silently_decoded(self):
        for payload in (b'\xff\xfe', b'x'*16385):
            with self.assertRaises((ValueError, UnicodeDecodeError)):
                WORKER['inspect_members'](package('fixture.m', payload), expected('fixture.m', payload))

    def test_preservation_runs_after_failure_and_never_promotes_it(self):
        primary = {'type': 'UnicodeDecodeError'}
        report = {'passed': False, 'failure': primary, 'private_files_unchanged': False}
        calls = []
        WORKER['finish_checks'](report, lambda: calls.append('checked'))
        self.assertEqual(calls, ['checked'])
        self.assertTrue(report['private_files_unchanged'])
        self.assertFalse(report['passed'])
        self.assertIs(report['failure'], primary)
        def failed_check(): raise ValueError('manufactured preservation failure')
        WORKER['finish_checks'](report, failed_check)
        self.assertFalse(report['passed'])
        self.assertFalse(report['private_files_unchanged'])
        self.assertIs(report['failure'], primary)
        success = {'passed': True, 'failure': None, 'private_files_unchanged': False}
        WORKER['finish_checks'](success, failed_check)
        self.assertFalse(success['passed'])
        self.assertEqual(success['failure']['type'], 'ValueError')


if __name__ == '__main__':
    unittest.main()
