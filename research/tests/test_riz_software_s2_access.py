"""Pure HTTP-policy fixtures; never contact the publisher."""
import importlib.util
import io
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('riz_access', Path(__file__).resolve().parents[1] / 'scripts/acquire_riz_software_s2.py')
access = importlib.util.module_from_spec(spec)
spec.loader.exec_module(access)

class Response(io.BytesIO):
    def __init__(self, body, status=200, headers=None):
        super().__init__(body); self.status = status; self.headers = headers or {}

class RizAccess(unittest.TestCase):
    def test_exact_cap_is_incomplete_and_sentinel_is_counted(self):
        body, complete = access.read_body(Response(b'x' * 16385))
        self.assertEqual(len(body), 16384)
        self.assertFalse(complete)

    def test_short_complete_and_declared_truncation(self):
        self.assertEqual(access.read_body(Response(b'ode', headers={'Content-Length': '3'})), (b'ode', True))
        with self.assertRaises(ValueError):
            access.read_body(Response(b'ode', headers={'Content-Length': '4'}))

    def test_only_one_exact_https_redirect(self):
        requests = []
        responses = [Response(b'unread', 302, {'Location': 'https://publisher.example/exact?signature=abc'}), Response(b'ode')]
        def opener(request, timeout):
            requests.append(request.full_url); return responses.pop(0)
        body, complete, chain = access.fetch(opener)
        self.assertEqual(body, b'ode'); self.assertTrue(complete)
        self.assertEqual(requests, [access.URL, 'https://publisher.example/exact?signature=abc'])
        self.assertEqual([r['status'] for r in chain], [302, 200])
        for destination in ['http://publisher.example/x', 'https://user:pw@publisher.example/x', '/relative']:
            with self.assertRaises(ValueError): access.redirect_target(destination)
        with self.assertRaises(ValueError):
            access.fetch(lambda request, timeout: Response(b'', 302, {'Location': 'https://publisher.example/again'}))

if __name__ == '__main__': unittest.main()
