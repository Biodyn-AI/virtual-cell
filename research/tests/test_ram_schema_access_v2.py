"""Synthetic redirect/status/privacy controls; no publisher requests or targets."""
import importlib.util
import io
from pathlib import Path
import types
import unittest
import urllib.error
import urllib.parse
import urllib.request
import tempfile
import json
from unittest.mock import patch
from contextlib import redirect_stdout

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('ram_v2',ROOT/'scripts/ram_schema_access_v2.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


class Response:
    def __init__(self,status=206,headers=None,body=b''):
        self.status=status;self.headers=headers or {};self.stream=io.BytesIO(body);self.closed=False
    def read(self,n):return self.stream.read(n)
    def close(self):self.closed=True


class OpenerTests(unittest.TestCase):
    def request(self):
        return urllib.request.Request(driver.CORE.URL,headers={'Range':'bytes=1-3','Accept-Encoding':'identity','Host':'untrusted-host','Cookie':'SECRET_COOKIE'})

    def test_old_host_copy_is_red_and_new_fresh_headers_are_green(self):
        seen=[]
        class Fake:
            def open(self,request,timeout):
                # The genuine stdlib do_request_ adds Host only when absent.
                if not request.has_header('Host'):
                    request.add_unredirected_header('Host',urllib.parse.urlsplit(request.full_url).netloc)
                seen.append(dict(request.header_items()))
                if len(seen)==1:
                    raise urllib.error.HTTPError(request.full_url,302,'synthetic',
                        {'Location':'https://s3-eu-west-1.amazonaws.com/fake/object?signature=SECRET_QUERY'},io.BytesIO())
                return Response()
        http=driver.FixedOpener(lambda:None,opener=Fake())
        self.assertEqual(http(self.request()).status,206)
        self.assertEqual([x['Host'] for x in seen],['ndownloader.figshare.com','s3-eu-west-1.amazonaws.com'])
        self.assertTrue(all('Cookie' not in x for x in seen))
        self.assertNotIn('SECRET',repr(http.evidence()))
        self.assertEqual([x['status'] for x in http.evidence()['requests'][0]['hops']],[302,206])

    def test_nonredirect_error_keeps_actual_status_and_never_reads_body(self):
        class Body(io.BytesIO):
            def read(self,*args):raise AssertionError('Error body must remain unread')
        class Fake:
            def open(self,request,timeout):raise urllib.error.HTTPError(request.full_url,403,'synthetic',{},Body())
        http=driver.FixedOpener(lambda:None,opener=Fake())
        with self.assertRaises(driver.RequestError) as caught:http(self.request())
        self.assertEqual(caught.exception.status,403)
        self.assertEqual(http.evidence()['requests'][0]['hops'][0]['status'],403)
        self.assertNotIn('SECRET',str(caught.exception))

    def test_200_stays_unread_and_is_rejected_by_immutable_transport(self):
        class Forbidden(Response):
            def read(self,n):raise AssertionError('Ignored Range body read')
        response=Forbidden(200)
        http=driver.FixedOpener(lambda:None,opener=types.SimpleNamespace(open=lambda *a,**k:response))
        transport=driver.CORE.Transport(10,10,lambda:None,opener=http)
        with self.assertRaises(driver.CORE.AccessError):transport.fetch(1,3)
        self.assertEqual(transport.received,0);self.assertTrue(response.closed)
        self.assertEqual(http.evidence()['requests'][0]['hops'][0]['status'],200)

    def test_unsafe_redirect_and_loop_fail_before_extra_open(self):
        for destination in ['http://example.org/x','https://user:SECRET@example.org/x','https://localhost/x']:
            calls=[]
            class Fake:
                def open(self,request,timeout):calls.append(request);return Response(302,{'Location':destination})
            http=driver.FixedOpener(lambda:None,opener=Fake())
            with self.subTest(destination=destination),self.assertRaises(driver.RequestError):http(self.request())
            self.assertEqual(len(calls),1)
        calls=[]
        class Loop:
            def open(self,request,timeout):calls.append(request);return Response(302,{'Location':driver.CORE.URL})
        with self.assertRaises(driver.RequestError):driver.FixedOpener(lambda:None,opener=Loop())(self.request())
        self.assertEqual(len(calls),4)

    def test_partial_range_and_header_identity_still_use_old_checks(self):
        http=driver.FixedOpener(lambda:None,opener=types.SimpleNamespace(open=lambda *a,**k:
            Response(206,{'Content-Range':'bytes 1-3/10','Content-Length':'3'},b'ab')))
        transport=driver.CORE.Transport(10,10,lambda:None,opener=http)
        with self.assertRaises(driver.CORE.AccessError):transport.fetch(1,3)
        self.assertEqual(transport.received,2)
        self.assertFalse(transport.requests[0]['complete'])


class ContractTests(unittest.TestCase):
    def test_old_module_is_immutable_and_old_run_is_never_the_dispatcher(self):
        self.assertEqual(driver.sha(ROOT/'scripts/ram_schema_access.py'),driver.CORE_SHA)
        self.assertNotEqual(driver.CACHE,driver.CORE.CACHE)
        self.assertEqual(driver.CORE.LIMITS['code_bytes'],106496)
        self.assertEqual(driver.LIMITS['code_bytes'],131072)
        with self.assertRaises(driver.CORE.AccessError):driver.require_plan({'status':'DRAFT'})
        self.assertIn('code_history/review_ram_schema_v2_A_peer_v1.py',driver.CODE_FILES)

    def test_whole_stage_inventory_includes_all_receipts_and_distinct_profiles(self):
        self.assertEqual(len(driver.CODE_FILES),len(set(driver.CODE_FILES)))
        for stage in 'ABC':
            for name in [f'models/ram_schema_v2_{stage}_draft_v1.json',f'models/ram_schema_v2_{stage}_v1.json',
                         f'runs/ram_schema_v2_{stage}_v1.json']:
                self.assertIn(name,driver.CODE_FILES)

    def test_future_pairing_is_compatibility_not_export_execution_identity(self):
        row={'data_rows':2,'row_ID_SHA256':'same'}
        p=driver.pairing_scope(row,row)
        self.assertTrue(p['positional_compatibility_verified'])
        self.assertFalse(p['exact_export_execution_lineage_verified'])
        self.assertTrue(p['depositor_declared_alignment_assumed'])
        self.assertNotIn('authenticated_positional_pairing',p)

    def test_B_prebody_failure_reports_zero_ERK_acquisition(self):
        fake_os=types.SimpleNamespace(umask=lambda *a:None,sched_setaffinity=lambda *a:None)
        fake_resource=types.SimpleNamespace(RLIMIT_CORE=0,RLIMIT_CPU=1,RLIMIT_AS=2,setrlimit=lambda *a:None)
        def stop_before_body(*args):raise driver.CORE.AccessError('SYNTHETIC_PREBODY')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'runs').mkdir();plan=root/'plan.json'
            plan.write_text(json.dumps({'stage':'B','input_SHA256':{}}))
            with patch.multiple(driver,ROOT=root,CACHE=root/'private',os=fake_os,resource=fake_resource,
                authenticate=lambda *a:None,resources=lambda *a,**k:{},cache_usage=lambda:(0,0),prior=stop_before_body,
                FixedOpener=lambda *a:types.SimpleNamespace(evidence=lambda:{}),
                shutil=types.SimpleNamespace(disk_usage=lambda *a:types.SimpleNamespace(free=2*1024**3))),redirect_stdout(io.StringIO()):
                self.assertEqual(driver.run(plan,'synthetic'),1)
            observed=json.loads((root/'runs/ram_schema_v2_B_v1.json').read_text())
        self.assertEqual(observed['ERK_member_body_bytes_read'],0)
        self.assertFalse(observed['opaque_outcome_bytes_acquired'])
        self.assertFalse(observed['verified_complete_ERK_workbook'])


if __name__=='__main__':unittest.main()
