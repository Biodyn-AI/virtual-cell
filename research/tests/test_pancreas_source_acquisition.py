"""Pure transport/identity/resource guards; no HTTP or native model calls."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pancreas_source', ROOT/'scripts/acquire_pancreas_source_v1.py')
source = importlib.util.module_from_spec(spec); spec.loader.exec_module(source)


def identity(body):
    return {'bytes': len(body), 'git_blob_sha1': hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()}


class AcquisitionTests(unittest.TestCase):
    def test_draft_schema_identity_and_phase_file_gates(self):
        plan = {'schema': source.SCHEMA, 'status': 'FROZEN_ROOT_AUTHORIZED',
                'source': source.SELECTED, 'destination': str(source.DEST), 'phase_files': source.PHASE_FILES}
        source.require_frozen(plan)
        for key, value in [('schema', 'other'), ('status', 'DRAFT'), ('source', {}),
                           ('destination', '/tmp/x'), ('phase_files', [])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                source.require_frozen(dict(plan, **{key: value}))

    def test_size_and_git_blob_before_parser(self):
        body = b'<sbml><model id="toy"/></sbml>'
        row = identity(body)
        digest, summary = source.inspect_verified(body, row)
        self.assertEqual(digest, hashlib.sha256(body).hexdigest())
        self.assertEqual(summary['model_attributes']['id'], 'toy')
        calls = []
        for changed in (body+b'X', body[:-1], b'x'*len(body)):
            with self.subTest(body=changed), self.assertRaises(ValueError):
                source.inspect_verified(changed, row, parser=lambda raw: calls.append(raw))
        self.assertEqual(calls, [])

    def test_exclusive_fresh_paths_include_dangling_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cache = root/'fresh'; result = root/'result'
            source.require_fresh(cache, result)
            result.symlink_to(root/'missing')
            with self.assertRaises(ValueError): source.require_fresh(cache, result)
            self.assertFalse(cache.exists())
            p = root/'bytes'; source.write_exclusive(p, b'old')
            with self.assertRaises(FileExistsError): source.write_exclusive(p, b'new')
            self.assertEqual(p.read_bytes(), b'old')

    def test_complete_future_code_and_private_reserves(self):
        gib = 1024**3
        source.check_resources(100, 2*gib, 7*gib, 1000, 1000, 1000, 0, 0)
        bad = [(gib-2*1024**2-10000, 2*gib, 7*gib, 0, 0, 0, 0, 0),
               (100, gib+2*1024**2, 7*gib, 0, 0, 0, 0, 0),
               (100, 2*gib, 5*gib, 0, 0, 0, 0, 0),
               (100, 2*gib, 7*gib, 65537, 0, 0, 0, 0),
               (100, 2*gib, 7*gib, 0, 2*1024**2, 0, 0, 0),
               (100, 2*gib, 7*gib, 0, 0, 0, 262145, 0)]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError): source.check_resources(*args)

    def test_borrowed_streaming_helper_rejects_truncation_overrun_and_wrong_blob(self):
        transport, guards = source.support()
        body = b'0123456789'; row = identity(body)
        class Response(io.BytesIO):
            status = 200
            headers = {}
        for payload in (body[:-1], body+b'X', b'x'*len(body)):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                transport.fetch_blob('https://example.invalid', len(body), row['git_blob_sha1'],
                                     opener=lambda *args, **kwargs: Response(payload))
        self.assertEqual(transport.fetch_blob('https://example.invalid', len(body), row['git_blob_sha1'],
                         opener=lambda *args, **kwargs: Response(body)), body)

    def test_reused_redirect_guard_closes_without_body_read(self):
        _, guards = source.support()
        class Redirect:
            closed = False
            def close(self): self.closed = True
            def read(self, *args): raise AssertionError('Redirect body accessed')
        for status in (301, 302, 303, 307, 308):
            response = Redirect()
            with self.subTest(status=status), self.assertRaises(ValueError):
                getattr(guards.NoRedirect(), 'http_error_'+str(status))(None, response, status, '', {})
            self.assertTrue(response.closed)

    def test_bounded_response_capture_preserves_failed_prefix(self):
        class Response(io.BytesIO):
            status = 200
            headers = {}
        actual = Response(b'prefix'); captured = bytearray()
        with source.CapturedResponse(actual, captured) as response:
            self.assertEqual(response.read(3), b'pre')
            with self.assertRaises(ValueError): response.read(-1)
        self.assertEqual(captured, b'pre')
        self.assertTrue(actual.closed)


if __name__ == '__main__': unittest.main()
