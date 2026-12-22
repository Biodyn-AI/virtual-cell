"""Manufactured XML/containers only; no retained Methods or private reads."""
import gzip
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import unittest
import zipfile

SOURCE = Path(__file__).resolve().parents[1]/'scripts/inspect_mcf10a_methods_math_v1.py'
spec = importlib.util.spec_from_file_location('methods_math_test_subject', SOURCE)
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


def document(body):
    return ('<w:document xmlns:w="'+subject.W[:-1]+'" xmlns:m="'+subject.M[:-1]
            +'" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:xml="http://www.w3.org/XML/1998/namespace"><w:body>'
            +body+'</w:body></w:document>').encode()


def math(text='x'):
    return '<m:oMath><m:r><m:t>'+text+'</m:t></m:r></m:oMath>'


def container(xml):
    package = io.BytesIO()
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('word/document.xml', xml)
        archive.writestr('closed-table.bin', b'DO NOT OPEN')
    docx = package.getvalue()
    outer = io.BytesIO()
    with tarfile.open(fileobj=outer, mode='w') as archive:
        member = tarfile.TarInfo('methods.docx'); member.size = len(docx)
        archive.addfile(member, io.BytesIO(docx))
    compressed = gzip.compress(outer.getvalue())
    expected = {'tgz_bytes': len(compressed), 'tgz_sha256': subject.sha(compressed),
        'member': 'methods.docx', 'docx_bytes': len(docx), 'docx_sha256': subject.sha(docx),
        'XML_bytes': len(xml), 'XML_sha256': subject.sha(xml)}
    return compressed, expected


class MethodsMathTests(unittest.TestCase):
    def test_fraction_subscript_superscript_order_and_literal_text(self):
        body = '<w:p><w:r><w:t>CLOSED PROSE</w:t></w:r><m:oMathPara><m:oMath>'
        body += '<m:f><m:num><m:r><m:t> a </m:t></m:r></m:num>'
        body += '<m:den><m:sSubSup><m:e><m:r><m:t>x</m:t></m:r></m:e>'
        body += '<m:sub><m:r><m:t>i</m:t></m:r></m:sub>'
        body += '<m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSubSup></m:den></m:f>'
        body += '</m:oMath></m:oMathPara></w:p>'
        report = subject.inspect_math(document(body))
        self.assertTrue(report['passed'])
        self.assertEqual(report['counts']['permitted_math_elements'], {'oMath': 1, 'oMathPara': 1})
        tree = report['math'][0]['tree']['content'][0]['content'][0]
        self.assertEqual(tree['tag'], 'm:f')
        self.assertEqual([node['tag'] for node in tree['content']], ['m:num', 'm:den'])
        sub = tree['content'][1]['content'][0]
        self.assertEqual([node['tag'] for node in sub['content']], ['m:e', 'm:sub', 'm:sup'])
        publication = subject.encoded(report)
        self.assertIn(b' a ', publication); self.assertNotIn(b'CLOSED PROSE', publication)

    def test_closed_tables_fields_objects_deleted_and_nested_paragraphs(self):
        poison = ''.join('<w:tbl><w:tr><w:tc><w:p>'+math('TABLE_SECRET')+'</w:p></w:tc></w:tr></w:tbl>' for _ in range(13))
        for tag in ('fldSimple', 'drawing', 'pict', 'object', 'altChunk', 'del', 'moveFrom'):
            poison += '<w:p><w:'+tag+'>'+math('SECRET')+'</w:'+tag+'></w:p>'
        poison += '<w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r>'+math('FIELD_SECRET')
        poison += '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'+math('FIELD_RESULT')
        poison += '<w:r><w:fldChar w:fldCharType="end"/></w:r>'+math('ALLOWED')+'</w:p>'
        poison += '<w:sdt><w:p>'+math('NESTED_SECRET')+'</w:p></w:sdt>'
        poison += '<w:p><w:sdt><w:p>'+math('SECRET')+'</w:p></w:sdt></w:p>'
        poison += '<w:p><mc:AlternateContent><mc:Choice>'+math('SECRET')+'</mc:Choice></mc:AlternateContent></w:p>'
        report = subject.inspect_math(document(poison))
        self.assertEqual(report['counts']['table_subtrees_skipped'], 13)
        self.assertEqual(len(report['math']), 1)
        self.assertIn(b'ALLOWED', subject.encoded(report)); self.assertNotIn(b'SECRET', subject.encoded(report))

    def test_tainted_math_is_discarded_whole_and_zero_is_valid(self):
        for blocked in ('<w:object/>', '<w:p/>', '<mc:AlternateContent/>'):
            raw = document('<w:p><m:oMath><m:r><m:t>DO_NOT_PARTIALLY_EXPORT</m:t></m:r>'+blocked+'</m:oMath></w:p>')
            report = subject.inspect_math(raw)
            self.assertTrue(report['passed']); self.assertEqual(report['math'], [])
            self.assertEqual(report['counts']['blocked_math_roots'], 1)
            self.assertEqual(report['counts']['permitted_math_elements'], {'oMath': 0, 'oMathPara': 0})
        empty = subject.inspect_math(document('<w:p><w:r><w:t>ordinary prose</w:t></w:r></w:p>'))
        self.assertTrue(empty['passed']); self.assertEqual(empty['math'], [])

    def test_entity_depth_and_field_fail_closed(self):
        with self.assertRaises(ValueError): subject.inspect_math(b'<!DOCTYPE x [<!ENTITY t SYSTEM "file:///closed">]><x/>')
        with self.assertRaises(ValueError): subject.inspect_math(document('<w:p>'+('<m:r>'*32)+('</m:r>'*32)+'</w:p>'))
        for kind in ('end', 'separate', 'unknown'):
            with self.assertRaises(ValueError):
                subject.inspect_math(document('<w:p><w:fldChar w:fldCharType="'+kind+'"/></w:p>'))
        with self.assertRaises(ValueError): subject.inspect_math(document('<w:p><w:fldChar w:fldCharType="begin"/></w:p>'))

    def test_full_payload_cap_keeps_counts_without_subset(self):
        report = subject.inspect_math(document('<w:p>'+math('x'*17000)+'</w:p>'))
        self.assertFalse(report['passed']); self.assertIsNone(report['math'])
        self.assertEqual(report['counts']['exported_math_roots'], 1)
        self.assertGreater(report['math_payload_bytes'], 16384)
        self.assertEqual(len(report['math_payload_sha256']), 64)

    def test_bounded_container_exact_chain_and_crc(self):
        raw = document('<w:p>'+math()+'</w:p>'); compressed, expected = container(raw)
        self.assertEqual(subject.load_xml(compressed, expected), raw)
        for key in ('tgz_sha256', 'docx_sha256', 'XML_sha256'):
            bad = dict(expected); bad[key] = '0'*64
            with self.assertRaises(ValueError): subject.load_xml(compressed, bad)
        bad = dict(expected); bad['member'] = 'wrong.docx'
        with self.assertRaises(ValueError): subject.load_xml(compressed, bad)
        corrupt = bytearray(compressed); corrupt[-8] ^= 1
        bad = dict(expected); bad['tgz_sha256'] = subject.sha(corrupt)
        with self.assertRaises((ValueError, OSError)): subject.load_xml(bytes(corrupt), bad)

    def test_final_checks_keep_first_failure_and_never_promote(self):
        report = {'passed': False, 'failure': {'type': 'First'}}
        subject.finish_checks(report, lambda: None)
        self.assertFalse(report['passed']); self.assertTrue(report['private_files_unchanged'])
        def broken(): raise ValueError('Preservation')
        subject.finish_checks(report, broken)
        self.assertEqual(report['failure'], {'type': 'First'})
        report = {'passed': True, 'failure': None}
        subject.finish_checks(report, broken)
        self.assertFalse(report['passed']); self.assertIsNotNone(report['failure'])

    def test_worst_size_full_publication_or_explicit_false_cap(self):
        pins = {name: 'f'*64 for name in subject.INPUTS}
        report = subject.new_report('f'*64, 'e'*64, pins)
        # Choose the largest permitted complete manufactured tree array.
        audit = subject.inspect_math(document('<w:p>'+math('x'*15000)+'</w:p>'))
        padding = subject.MAX_MATH-audit['math_payload_bytes']
        audit = subject.inspect_math(document('<w:p>'+math('x'*(15000+padding))+'</w:p>'))
        self.assertTrue(audit['passed']); self.assertEqual(audit['math_payload_bytes'], subject.MAX_MATH)
        report.update(passed=True, math_audit=audit, private_files_unchanged=True, elapsed_seconds=29.999999999)
        publication = subject.publication_bytes(report)
        self.assertLessEqual(len(publication), 20480)
        self.assertEqual(publication, subject.encoded(report))
        # Even unexpected extra publication overhead cannot produce a partial success.
        report['extra_diagnostic'] = 'x'*5000
        full = subject.encoded(report); reduced = json.loads(subject.publication_bytes(report))
        self.assertFalse(reduced['passed']); self.assertEqual(reduced['failure'], {'type': 'RESULT_CAP'})
        self.assertIsNone(reduced['math_audit']['math'])
        self.assertEqual(reduced['full_candidate_sha256'], subject.sha(full))
        self.assertEqual(reduced['full_candidate_bytes'], len(full))
        self.assertEqual(reduced['math_audit']['counts'], audit['counts'])


if __name__ == '__main__': unittest.main()
