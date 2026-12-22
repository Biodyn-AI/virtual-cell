"""Pure guards: no network, acquired-model import or kinetic evaluation."""
import copy
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest


PATH = Path(__file__).resolve().parents[1] / 'scripts/acquire_mtor_source_v1.py'
spec = importlib.util.spec_from_file_location('mtor_source_acquisition', PATH)
acquisition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acquisition)


class SourceAcquisitionTests(unittest.TestCase):
    def test_exact_plan_gate_and_source_pins(self):
        plan = {'schema': acquisition.SCHEMA, 'status': 'FROZEN_ROOT_REVIEWED',
                'sources': acquisition.SOURCES, 'cache': str(acquisition.CACHE)}
        acquisition.require_plan(plan)
        for key, value in [('status', 'DRAFT'), ('schema', 'other'), ('cache', '/tmp/x')]:
            with self.subTest(key=key):
                changed = copy.deepcopy(plan)
                changed[key] = value
                with self.assertRaises(ValueError): acquisition.require_plan(changed)
        changed = copy.deepcopy(plan)
        changed['sources'][0]['bytes'] += 1
        with self.assertRaises(ValueError): acquisition.require_plan(changed)

    def test_exact_body_and_trailing_byte(self):
        body = b'<sbml/>'
        row = {'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
        acquisition.verify_body(body, row)
        for changed in (body + b'X', body[:-1], b'x' * len(body)):
            with self.subTest(changed=changed):
                with self.assertRaises(ValueError): acquisition.verify_body(changed, row)

    def test_bounded_fetch_uses_identity_and_stops_at_sentinel(self):
        class Response(io.BytesIO):
            status = 200
            headers = {}
        response = Response(b'abc' * 100)
        seen = []
        def opener(request, timeout):
            seen.append((request.get_header('Accept-encoding'), timeout))
            return response
        with self.assertRaises(ValueError):
            acquisition.fetch({'url': 'https://www.biomodels.org/x', 'bytes': 2,
                               'sha256': 'invalid'}, opener)
        self.assertEqual(seen, [('identity', 20)])
        self.assertTrue(response.closed)

    def test_redirect_closed_without_reading_body(self):
        class Redirect:
            closed = False
            def close(self): self.closed = True
            def read(self, *args): raise AssertionError('Redirect body drained')
        for code in (301, 302, 303, 307, 308):
            response = Redirect()
            with self.subTest(code=code), self.assertRaises(ValueError):
                getattr(acquisition.NoRedirect(), 'http_error_' + str(code))(
                    None, response, code, '', {})
            self.assertTrue(response.closed)

    def test_encoded_partial_and_length_mismatch_rejected(self):
        for status, headers in [(206, {}), (200, {'Content-Encoding': 'gzip'}),
                                (200, {'Content-Length': '7'})]:
            class Response(io.BytesIO): pass
            response = Response(b'abc')
            response.status, response.headers = status, headers
            with self.subTest(status=status, headers=headers), self.assertRaises(ValueError):
                acquisition.fetch({'url': 'https://www.biomodels.org/x', 'bytes': 3,
                                   'sha256': hashlib.sha256(b'abc').hexdigest()},
                                  lambda *args, **kwargs: response)

    def test_exclusive_write_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'source'
            acquisition.write_exclusive(target, b'original')
            with self.assertRaises(FileExistsError): acquisition.write_exclusive(target, b'new')
            self.assertEqual(target.read_bytes(), b'original')
            link = root / 'link'
            link.symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError): acquisition.cache_usage(link)

    def test_dangling_result_symlink_rejected_before_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'result.json'
            cache = root / 'fresh_cache'
            acquisition.require_fresh(output, cache)
            output.symlink_to(root / 'missing')
            with self.assertRaises(ValueError): acquisition.require_fresh(output, cache)
            self.assertFalse(cache.exists())

    def test_full_future_cache_and_project_reserve(self):
        gib = 1024**3
        acquisition.check_resources(100, 2 * gib, 0, 0)
        for args in [(gib - 3 * 1024**2, 2*gib, 0, 0),
                     (100, gib + 2*1024**2, 0, 0),
                     (100, 2*gib, 2*1024**2 + 1, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                acquisition.check_resources(*args)

    def test_static_xml_summary_does_not_evaluate_math(self):
        body = b'<sbml xmlns="urn:test" level="2" version="4"><model id="x"><listOfSpecies><species id="A"/></listOfSpecies><listOfReactions><reaction id="r"><kineticLaw><math><apply><unknown/></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>'
        summary = acquisition.static_summary(body)
        self.assertEqual(summary['species'], 1)
        self.assertEqual(summary['reactions'], 1)
        self.assertEqual(summary['kinetic_laws'], 1)
        self.assertEqual(summary['math_evaluations'], 0)


if __name__ == '__main__': unittest.main()
