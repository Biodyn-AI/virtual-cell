"""Manufactured ZIP/XML/HTTP controls only; no publisher or response data."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ram_access', ROOT/'scripts/ram_schema_access.py')
access = importlib.util.module_from_spec(spec)
spec.loader.exec_module(access)
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'


def archive(payloads, streaming=False, zip64=False):
    class Pipe(io.BytesIO):
        def seekable(self): return False
        def seek(self, *args): raise io.UnsupportedOperation()
    target = Pipe() if streaming else io.BytesIO()
    with patch.object(zipfile, 'ZIP64_LIMIT', 0 if zip64 else zipfile.ZIP64_LIMIT):
        with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as writer:
            for name, body in payloads.items(): writer.writestr(name, body)
    return target.getvalue()


class TransportTests(unittest.TestCase):
    def test_rejected_200_body_is_never_read(self):
        class Response:
            status = 200
            headers = {}
            def close(self): pass
            def read(self, *args): raise AssertionError('Forbidden body read')
        transport = access.Transport(100, 1000, lambda: None, opener=lambda request: Response())
        with self.assertRaisesRegex(access.AccessError, 'HTTP_RANGE'):
            list(transport.chunks(0, 3))

    def test_exact_range_and_budget_precede_request(self):
        requests = []
        class Response:
            status = 206
            headers = {'Content-Range': 'bytes 2-4/10', 'Content-Length': '3'}
            def __init__(self): self.stream = io.BytesIO(b'abc')
            def read(self, size): return self.stream.read(size)
            def close(self): pass
        def open_response(request): requests.append(request); return Response()
        transport = access.Transport(10, 5, lambda: None, opener=open_response)
        self.assertEqual(transport.fetch(2, 3), b'abc')
        self.assertEqual(transport.received, 3)
        with self.assertRaisesRegex(access.AccessError, 'NETWORK_CAP'): transport.fetch(2, 3)
        self.assertEqual(len(requests), 1)

    def test_encoding_and_changed_object_reject_before_body(self):
        for changed in [{'Content-Encoding':'gzip'},{'ETag':'new'}]:
            class Response:
                status=206
                headers={'Content-Range':'bytes 0-2/10','Content-Length':'3',**changed}
                def read(self,n):raise AssertionError('Rejected body must remain unread')
                def close(self):pass
            transport=access.Transport(10,10,lambda:None,opener=lambda request:Response(),validators={'ETag':'old'})
            with self.subTest(changed=changed),self.assertRaises(access.AccessError):transport.fetch(0,3)
            self.assertEqual(transport.received,0)
            self.assertFalse(transport.requests[0]['complete'])


class OuterZipTests(unittest.TestCase):
    def check_zip(self, streaming=False, zip64=False):
        contents = {'folder/erk.xlsx': b'opaque outcome bytes', 'folder/tx.xlsx': b'metadata workbook'}
        raw = archive(contents, streaming, zip64)
        requests = []
        def fetch(start, length):
            requests.append((start, length)); return raw[start:start+length]
        found = access.inspect_archive(fetch, len(raw), {n: len(b) for n, b in contents.items()})
        self.assertEqual(set(found['members']), set(contents))
        for name, row in found['members'].items():
            self.assertEqual(row['expanded_bytes'], len(contents[name]))
            self.assertEqual(row['body_end']-row['body_start'], row['compressed_bytes'])
            # No request intersects any compressed body, even in tiny fixtures.
            self.assertTrue(all(start+length <= row['body_start'] or start >= row['body_end']
                                for start, length in requests))
        return found

    def test_normal_descriptor_and_zip64_metadata(self):
        for flags in [(False, False), (True, False), (False, True), (True, True)]:
            with self.subTest(flags=flags): self.check_zip(*flags)

    def test_wrong_declared_member_and_duplicate_name_reject(self):
        raw = archive({'a': b'x'})
        with self.assertRaises(access.AccessError):
            access.inspect_archive(lambda p, n: raw[p:p+n], len(raw), {'a': 2})
        target = io.BytesIO()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(target, 'w') as writer:
                writer.writestr('a', b'x'); writer.writestr('a', b'y')
        raw = target.getvalue()
        with self.assertRaisesRegex(access.AccessError, 'ZIP_DUPLICATE'):
            access.inspect_archive(lambda p, n: raw[p:p+n], len(raw), {'a': 1})

    def test_comment_footer_rejects_without_backscan_or_body(self):
        target=io.BytesIO()
        with zipfile.ZipFile(target,'w') as writer:
            writer.writestr('a',b'OPAQUE_PAYLOAD');writer.comment=b'comment'
        raw=target.getvalue();requests=[]
        def fetch(p,n):requests.append((p,n));return raw[p:p+n]
        with self.assertRaisesRegex(access.AccessError,'ZIP_FOOTER_ZERO_COMMENT_REQUIRED'):
            access.inspect_archive(fetch,len(raw),{'a':14})
        self.assertEqual(requests,[(len(raw)-22,22)])

    def test_malformed_descriptor_and_extra_ranges_reject_before_payload_read(self):
        import struct
        contents={'a':b'A_RESERVED_PAYLOAD','b':b'B_RESERVED_PAYLOAD'}
        original=archive(contents,streaming=True)
        with zipfile.ZipFile(io.BytesIO(original)) as z:items=z.infolist()
        ranges=[]
        for item in items:
            names,extras=struct.unpack_from('<HH',original,item.header_offset+26)
            begin=item.header_offset+30+names+extras;ranges.append((begin,begin+item.compress_size))
        for mutation in ['descriptor','extra']:
            raw=bytearray(original)
            if mutation=='descriptor':
                cd=raw.index(b'PK\x01\x02');struct.pack_into('<I',raw,cd+20,ranges[1][0]+1-ranges[0][0])
            else:struct.pack_into('<H',raw,items[0].header_offset+28,ranges[1][0]+1-ranges[0][0])
            requests=[]
            def fetch(p,n):requests.append((p,n));return bytes(raw[p:p+n])
            with self.subTest(mutation=mutation),self.assertRaises(access.AccessError):
                access.inspect_archive(fetch,len(raw),{n:len(b) for n,b in contents.items()})
            self.assertTrue(all(p+n<=begin or p>=end for p,n in requests for begin,end in ranges),mutation)

    def test_undersized_descriptor_never_probes_the_compressed_tail(self):
        import struct
        original=archive({'a':bytes(range(256))},streaming=True)
        with zipfile.ZipFile(io.BytesIO(original)) as z:info=z.infolist()[0]
        names,extras=struct.unpack_from('<HH',original,info.header_offset+26)
        begin=info.header_offset+30+names+extras;end=begin+info.compress_size
        for decrease in [2,4]:
            raw=bytearray(original);cd=raw.index(b'PK\x01\x02')
            struct.pack_into('<I',raw,cd+20,info.compress_size-decrease);requests=[]
            def fetch(p,n):requests.append((p,n));return bytes(raw[p:p+n])
            with self.subTest(decrease=decrease),self.assertRaises(access.AccessError):
                access.inspect_archive(fetch,len(raw),{'a':256})
            self.assertTrue(all(p+n<=begin or p>=end for p,n in requests))

    def test_unsigned_descriptor_and_ambiguous_short_size_are_safe(self):
        import struct
        original=archive({'a':bytes(range(256))},streaming=True)
        with zipfile.ZipFile(io.BytesIO(original)) as z:info=z.infolist()[0]
        n,x=struct.unpack_from('<HH',original,info.header_offset+26);begin=info.header_offset+30+n+x
        end=begin+info.compress_size;self.assertEqual(original[end:end+4],b'PK\x07\x08')
        unsigned=bytearray(original[:end]+original[end+4:])
        offset=struct.unpack_from('<I',unsigned,len(unsigned)-6)[0]
        struct.pack_into('<I',unsigned,len(unsigned)-6,offset-4)
        for shrink in [0,4]:
            raw=bytearray(unsigned)
            if shrink:struct.pack_into('<I',raw,raw.index(b'PK\x01\x02')+20,info.compress_size-shrink)
            requests=[]
            def fetch(p,n):requests.append((p,n));return bytes(raw[p:p+n])
            if shrink:
                with self.assertRaises(access.AccessError):access.inspect_archive(fetch,len(raw),{'a':256})
            else:self.assertEqual(access.inspect_archive(fetch,len(raw),{'a':256})['members']['a']['descriptor_bytes'],12)
            self.assertTrue(all(p+n<=begin or p>=end for p,n in requests))

    def test_failed_range_keeps_received_count_and_request_digest(self):
        class Response:
            status=206;headers={'Content-Range':'bytes 0-2/10','Content-Length':'3'}
            def __init__(self):self.stream=io.BytesIO(b'ab')
            def read(self,n):return self.stream.read(n)
            def close(self):pass
        transport=access.Transport(10,10,lambda:None,opener=lambda request:Response())
        with self.assertRaises(access.AccessError):transport.fetch(0,3)
        self.assertEqual(transport.received,2)
        self.assertEqual(transport.requests[0]['received_bytes'],2)
        self.assertFalse(transport.requests[0]['complete'])

    def test_other_phase_credit_is_exact_bounded_and_alias_free(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);(root/'a').write_bytes(b'abc')
            self.assertEqual(access.inventory_remaining(root,['a','future'],10),(7,3))
            for files in [['../escape'],['a','a'],['/absolute']]:
                with self.subTest(files=files),self.assertRaises(access.AccessError):
                    access.inventory_remaining(root,files,10)
            (root/'alias').symlink_to(root/'a')
            with self.assertRaises(access.AccessError):access.inventory_remaining(root,['alias'],10)


class StreamTests(unittest.TestCase):
    def test_lossless_outer_stream_and_failure_retention(self):
        import zlib
        body = b'opaque\0payload'*100
        compressor = zlib.compressobj(wbits=-15)
        packed = compressor.compress(body)+compressor.flush()
        row = {'compression': 8, 'expanded_bytes': len(body), 'compressed_bytes': len(packed),
               'CRC32': zlib.crc32(body)}
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)/'target.partial'
            saved = access.stream_member([packed[:5], packed[5:]], p, row, lambda: None)
            self.assertEqual(p.read_bytes(), body)
            self.assertEqual(saved['SHA256'], hashlib.sha256(body).hexdigest())
            bad = Path(name)/'bad.partial'
            with self.assertRaises(access.AccessError):
                access.stream_member([packed+b'extra'], bad, row, lambda: None)
            self.assertTrue(bad.exists())


class XmlTests(unittest.TestCase):
    def parse(self, body, kind='erk', strings=None, chunk=1):
        handler = access.SheetMetadata(kind, strings or {})
        access.parse_xml(io.BytesIO(body), handler, 100000, lambda: None, chunk_size=chunk)
        return handler.finish()

    def test_response_text_shared_indices_and_formulas_never_resolve(self):
        secret = 'DO_NOT_EXPOSE_RESPONSE_SENTINEL'
        body = (f'<worksheet xmlns="{NS}"><dimension ref="A1:B999"/><sheetData>'
                '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>frame2</t></is></c></row>'
                f'<row r="2"><c r="A2" t="s"><v>{secret}</v></c><c r="B2"><f>{secret}</f><v>1e9999</v></c></row>'
                f'<row r="3"><c r="A3" t="inlineStr"><is><t>{secret}</t></is></c></row>'
                '</sheetData></worksheet>').encode()
        observed = self.parse(body)
        self.assertEqual(observed['header_cells'], {'A': ('s', '0'), 'B': ('inlineStr', 'frame2')})
        self.assertEqual(observed['data_rows'], 2)
        self.assertEqual(observed['dimension_advisory'], 'A1:B999')
        self.assertNotIn(secret, repr(observed))

    def test_duplicate_gap_and_dtd_fail_without_original_text(self):
        for rows in ['<row r="1"/><row r="1"/>', '<row r="1"/><row r="3"/>']:
            with self.subTest(rows=rows), self.assertRaises(access.AccessError):
                self.parse(f'<worksheet xmlns="{NS}"><sheetData>{rows}</sheetData></worksheet>'.encode())
        secret = b'<!DOCTYPE worksheet [<!ENTITY private "HIDDEN_SECRET">]><worksheet/>'
        with self.assertRaises(access.AccessError) as caught: self.parse(secret)
        self.assertNotIn('HIDDEN_SECRET', str(caught.exception))

    def test_utf16_dtd_is_rejected_before_entity_characters(self):
        source=(f'<!DOCTYPE worksheet [<!ENTITY private "HIDDEN_SECRET">]>'
                f'<worksheet xmlns="{NS}"><sheetData><row r="1"><c r="A1" t="inlineStr">'
                '<is><t>&private;</t></is></c></row></sheetData></worksheet>')
        with self.assertRaises(access.AccessError) as caught:
            self.parse(source.encode('utf-16'),chunk=1)
        self.assertEqual(caught.exception.code,'XML_DTD')
        self.assertNotIn('HIDDEN_SECRET',str(caught.exception))

    def test_wrong_tx_header_stops_before_data_conversion(self):
        body=(f'<worksheet xmlns="{NS}"><sheetData><row r="1">'
              '<c r="A1" t="inlineStr"><is><t>Outcome</t></is></c></row>'
              '<row r="2"><c r="A2"><v>HIDDEN_RESPONSE</v></c></row></sheetData></worksheet>').encode()
        with self.assertRaises(access.AccessError) as caught:self.parse(body,'tx')
        self.assertEqual(caught.exception.code,'XML_TX_HEADERS')

    def test_tx_only_three_whitelisted_metadata_columns(self):
        cells = lambda r, values: '<row r="'+str(r)+'">'+''.join(
            f'<c r="{c}{r}" t="inlineStr"><is><t>{v}</t></is></c>' for c, v in zip('ABC', values))+'</row>'
        body = (f'<worksheet xmlns="{NS}"><sheetData>'+cells(1, ['Treatment','Well of Origin','Replicate'])+
                cells(2, ['EGF1ng/ml','3','1'])+cells(3, ['Imaging Media','5','2'])+'</sheetData></worksheet>').encode()
        observed = self.parse(body, 'tx')
        self.assertEqual(observed['data_rows'], 2)
        self.assertEqual(observed['groups'], {'1|3|EGF1ng/ml': 1, '2|5|Imaging Media': 1})

    def test_relationships_never_follow_external_or_escaping_targets(self):
        self.assertEqual(access.internal_target('xl/workbook.xml', 'worksheets/sheet1.xml'), 'xl/worksheets/sheet1.xml')
        for target in ['https://example.org/a', '../../../a', '//host/a', 'a\\b']:
            with self.subTest(target=target), self.assertRaises(access.AccessError):
                access.internal_target('xl/workbook.xml', target)

    def test_manufactured_full_workbook_resolves_only_frame_headers(self):
        def col(number):
            label=''
            while number:number,remainder=divmod(number-1,26);label=chr(65+remainder)+label
            return label
        headers=''.join(f'<c r="{col(i)}1" t="inlineStr"><is><t>Var{i}</t></is></c>' for i in range(1,191))
        secret='UNINTERPRETED_RESPONSE_SENTINEL'
        sheet=(f'<worksheet xmlns="{NS}"><sheetData><row r="1">{headers}</row>'
               f'<row r="2"><c r="A2" t="inlineStr"><is><t>{secret}</t></is></c></row></sheetData></worksheet>').encode()
        parts={'[Content_Types].xml':b'<Types/>','_rels/.rels':b'<Relationships><Relationship Id="r" Type="x/officeDocument" Target="xl/workbook.xml"/></Relationships>',
               'xl/workbook.xml':b'<workbook xmlns:r="urn:relations"><sheets><sheet name="Sheet1" r:id="r"/></sheets></workbook>',
               'xl/_rels/workbook.xml.rels':b'<Relationships><Relationship Id="r" Type="x/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
               'xl/worksheets/sheet1.xml':sheet}
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'synthetic.xlsx';p.write_bytes(archive(parts))
            observed=access.workbook_metadata(p,'erk',lambda:None,[0])
        self.assertEqual(observed['headers'],['Var'+str(i) for i in range(1,191)])
        self.assertEqual(observed['data_rows'],1)
        self.assertNotIn(secret,repr(observed))
        self.assertTrue(observed['inner_opened_XML_CRC_verified'])


class GateTests(unittest.TestCase):
    def test_draft_rejects_before_transport_or_target_parser(self):
        with self.assertRaises(access.AccessError): access.require_plan({'status': 'DRAFT'})

    def test_pairing_is_positional_and_dimensions_are_advisory(self):
        e = {'data_rows': 2, 'row_ID_SHA256': 'a', 'dimension_advisory': 'A1:ZZ999'}
        t = {'data_rows': 2, 'row_ID_SHA256': 'a', 'dimension_advisory': 'A1:C3'}
        observed = access.positional_pair(e, t)
        self.assertFalse(observed['independent_cell_ID_join'])
        self.assertTrue(observed['export_version_linkage_assumption'])
        with self.assertRaises(access.AccessError): access.positional_pair(e, dict(t, data_rows=3))

    def test_authentication_rechecks_prior_receipt_at_every_probe(self):
        plan={'stage':'B','input_SHA256':{},'approval_SHA256':{}}
        with patch.object(access,'require_plan'),patch.object(access,'digest',return_value='a'),\
             patch.object(access,'prior',side_effect=access.AccessError('PRIOR_STAGE_PIN')):
            with self.assertRaisesRegex(access.AccessError,'PRIOR_STAGE_PIN'):
                access.authenticate(plan,'a',Path('synthetic-plan'))


if __name__ == '__main__': unittest.main()
