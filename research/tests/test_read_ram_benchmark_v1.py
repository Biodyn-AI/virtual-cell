"""Manufactured streams only: no deposited workbook or response access."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ram_numeric_reader', ROOT/'scripts/read_ram_benchmark_v1.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'


def column(number):
    label = ''
    while number:
        number, rem = divmod(number-1, 26)
        label = chr(65+rem)+label
    return label


def response(rows, changes=None):
    changes = changes or {}
    header = ''.join(f'<c r="{column(j)}1" t="inlineStr"><is><t>df_erk{j}</t></is></c>' for j in range(1,191))
    body = [f'<row r="1">{header}</row>']
    for index, values in enumerate(rows, 2):
        cells = []
        for frame, value in values.items():
            default = f'<c r="{column(frame)}{index}"><v>{value}</v></c>'
            cells.append(changes.get((index, frame), default))
        body.append(f'<row r="{index}">{"".join(cells)}</row>')
    return f'<worksheet xmlns="{NS}"><sheetData>{"".join(body)}</sheetData></worksheet>'.encode()


def tx(rows, headers=('Treatment','Well of Origin','Replicate')):
    body = ['<row r="1">'+''.join(f'<c r="{c}1" t="inlineStr"><is><t>{v}</t></is></c>' for c,v in zip('ABC',headers))+'</row>']
    for index, (rep, well, treatment) in enumerate(rows, 2):
        body.append(f'<row r="{index}"><c r="A{index}" t="inlineStr"><is><t>{treatment}</t></is></c><c r="B{index}"><v>{well}</v></c><c r="C{index}"><v>{rep}</v></c></row>')
    return f'<worksheet xmlns="{NS}"><sheetData>{"".join(body)}</sheetData></worksheet>'.encode()


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.rows = [(1,1,'Imaging Media'), (2,2,'Imaging Media'), (3,3,'EGF1ng/ml'), (1,4,'EXCLUDED')]
        self.values = [{j: str(i+1) for j in range(20,42)} for i in range(4)]

    def aggregate(self, raw, phase='development', authorized=True):
        return reader.aggregate_response(io.BytesIO(raw), self.rows, phase, authorized=authorized)

    def test_gate_rejects_before_stream_or_zip_access(self):
        class Forbidden:
            def read(self, *_): raise AssertionError('Read before authorization')
        with self.assertRaisesRegex(reader.CORE.AccessError, 'NUMERIC_ACCESS_NOT_AUTHORIZED'):
            reader.aggregate_response(Forbidden(), self.rows, 'development')
        with patch.object(reader.zipfile, 'ZipFile', side_effect=AssertionError('ZIP opened')):
            with self.assertRaisesRegex(reader.CORE.AccessError, 'NUMERIC_ACCESS_NOT_AUTHORIZED'):
                reader.read_benchmark('x','y','z','development',authorized=False)
        with self.assertRaisesRegex(reader.CORE.AccessError, 'PHASE'):
            reader.aggregate_response(Forbidden(), self.rows, 'unknown', authorized=True)

    def test_phase_label_and_frame_gate_precedes_conversion(self):
        # Unselected text must never reach float(), including header-like strings.
        self.values[0][19] = self.values[0][42] = 'FRAME_POISON'
        for i in [1,2,3]: self.values[i] = {j:'HOLDOUT_OR_LABEL_POISON' for j in range(20,42)}
        with patch.object(reader, '_number', wraps=reader._number) as convert:
            result = self.aggregate(response(self.values))
        self.assertEqual(convert.call_count,22)
        self.assertEqual(result['well_metadata'], [[1,1,'Imaging Media'],[2,2,'Imaging Media'],[3,3,'EGF1ng/ml']])
        self.assertEqual(result['active_well_mask'],[True,False,False])
        self.assertEqual(result['sums'],[[1.0]*22,[0.0]*22,[0.0]*22])
        self.assertEqual(result['counts'],[[1]*22,[0]*22,[0]*22])
        self.assertEqual(result['blanks'],[[0]*22,[0]*22,[0]*22])

    def test_holdout_discards_development_and_excluded_poison(self):
        for i in [0,3]: self.values[i] = {j:'DEV_OR_LABEL_POISON' for j in range(20,42)}
        with patch.object(reader, '_number', wraps=reader._number) as convert:
            result = self.aggregate(response(self.values),'holdout')
        self.assertEqual(convert.call_count,44)
        self.assertEqual(result['active_well_mask'],[False,True,True])
        self.assertEqual(result['sums'][1:],[ [2.0]*22,[3.0]*22 ])

    def test_selected_invalid_error_shared_string_and_formula_fail_safely(self):
        for value in ['SECRET_BAD_NUMBER','NaN','inf','-Infinity','1e999','1_000']:
            self.values[0][20] = value
            with self.subTest(value=value):
                with self.assertRaises(reader.CORE.AccessError) as caught:
                    self.aggregate(response(self.values))
                self.assertNotIn(value,str(caught.exception))
        for fragment in ['<c r="T2" t="e"><v>SECRET_ERROR</v></c>',
                         '<c r="T2" t="s"><v>123</v></c>',
                         '<c r="T2"><f>SECRET_FORMULA</f><v>1</v></c>',
                         '<c r="T2"><t>SECRET_TEXT</t></c>',
                         '<c r="T2"><v>1</v><v>2</v></c>']:
            with self.subTest(fragment=fragment):
                with self.assertRaises(reader.CORE.AccessError) as caught:
                    self.aggregate(response(self.values,{(2,20):fragment}))
                self.assertNotIn('SECRET',str(caught.exception))

    def test_inactive_error_shared_string_and_formula_are_discarded(self):
        fragments = { (3,20):'<c r="T3" t="s"><v>SECRET_SST_ID</v></c>',
                      (4,20):'<c r="T4" t="e"><v>SECRET_ERROR</v></c>',
                      (5,20):'<c r="T5"><f>SECRET_FORMULA</f><v>SECRET_TEXT</v></c>' }
        result = self.aggregate(response(self.values,fragments))
        self.assertEqual(result['numeric_cells_converted'],22)

    def test_absent_and_explicit_blank_count_without_imputation(self):
        self.rows.insert(1,(1,1,'Imaging Media'))
        self.values.insert(1,{j:'-3' for j in range(20,42)})
        del self.values[0][20]
        self.values[0][21] = ''
        result = self.aggregate(response(self.values))
        self.assertEqual(result['sums'][0][:3],[-3.0,-3.0,-2.0])
        self.assertEqual(result['counts'][0][:3],[1,1,2])
        self.assertEqual(result['blanks'][0][:3],[1,1,0])
        del self.values[1][20]
        with self.assertRaisesRegex(reader.CORE.AccessError,'EMPTY_WELL_FRAME'):
            self.aggregate(response(self.values))

    def test_chunk_boundaries_rows_duplicates_and_header_coordinates(self):
        raw = response(self.values)
        class Tiny(io.BytesIO):
            def read(self, n=-1): return super().read(min(3,n) if n>=0 else 3)
        result = reader.aggregate_response(Tiny(raw),self.rows,'development',authorized=True)
        self.assertEqual(result['numeric_cells_converted'],22)
        for corrupt in [raw.replace(b'r="2"',b'r="3"',1),
                        raw.replace(b'<c r="T2">',b'<c r="T2"><v>1</v></c><c r="T2">',1),
                        raw.replace(b'r="GH1"',b'r="GI1"',1),raw.replace(b'r="T2"',b'r="T3"',1)]:
            with self.subTest(corrupt=corrupt[:20]),self.assertRaises(reader.CORE.AccessError):self.aggregate(corrupt)

    def test_dtd_and_entity_rejected_without_leaking_text(self):
        raw = response(self.values)
        dtd = b'<!DOCTYPE worksheet [<!ENTITY secret "SECRET_ENTITY">]>'
        for payload in [dtd+raw, ('<?xml version="1.0" encoding="UTF-16"?>'+dtd.decode()+raw.decode()).encode('utf-16')]:
            with self.subTest(payload=payload[:10]),self.assertRaises(reader.CORE.AccessError) as caught:self.aggregate(payload)
            self.assertNotIn('SECRET',str(caught.exception))

    def test_tx_header_validation_precedes_metadata_rows(self):
        result = reader.read_metadata(io.BytesIO(tx(self.rows)),{})
        self.assertEqual(result['row_map'],self.rows)
        self.assertEqual(result['data_rows'],4)
        expected = hashlib.sha256(b'1\n2\n3\n4\n5\n').hexdigest()
        self.assertEqual(result['row_ID_SHA256'],expected)
        bad = tx([(1,'SECRET_BAD_ID','SECRET_TREATMENT')],headers=('Wrong','Well of Origin','Replicate'))
        with self.assertRaisesRegex(reader.CORE.AccessError,'XML_TX_HEADERS') as caught:reader.read_metadata(io.BytesIO(bad),{})
        self.assertNotIn('SECRET',str(caught.exception))

    def test_shape_total_rows_and_finite_sum_checks(self):
        with self.assertRaisesRegex(reader.CORE.AccessError,'ROW_COUNT'):
            self.aggregate(response(self.values[:-1]))
        self.rows.insert(1,(1,1,'Imaging Media'));self.values.insert(1,{j:'1e308' for j in range(20,42)});self.values[0]={j:'1e308' for j in range(20,42)}
        with self.assertRaisesRegex(reader.CORE.AccessError,'AGGREGATE_NONFINITE'):
            self.aggregate(response(self.values))

    def test_whole_wrapper_hash_metadata_binding_and_no_erk_string_resolution(self):
        rows = self.rows[:3]
        raw_tx = tx(rows)
        metadata = reader.read_metadata(io.BytesIO(raw_tx),{})
        strings = ['Treatment','Well of Origin','Replicate','Imaging Media','EGF1ng/ml']
        for i,text in enumerate(strings):
            raw_tx = raw_tx.replace(f'<is><t>{text}</t></is>'.encode(),f'<v>{i}</v>'.encode())
        raw_tx = raw_tx.replace(b't="inlineStr"',b't="s"')
        facts = {'tx':{k:metadata[k] for k in ['data_rows','row_ID_SHA256','ordered_tx_metadata_SHA256','groups']},
                 'erk':{'data_rows':3,'row_ID_SHA256':metadata['row_ID_SHA256']}}
        facts['tx'].update(headers=['Treatment','Well of Origin','Replicate'],sheet_path='xl/worksheets/sheet1.xml')
        facts['erk'].update(headers=[f'df_erk{i}' for i in range(1,191)],sheet_path='xl/worksheets/sheet1.xml')
        with tempfile.TemporaryDirectory() as directory:
            erk, tx_path, structural = [Path(directory)/n for n in ['erk.xlsx','tx.xlsx','metadata.json']]
            with zipfile.ZipFile(erk,'w') as z:
                z.writestr('xl/worksheets/sheet1.xml',response(self.values[:3]))
                z.writestr('xl/sharedStrings.xml','<!DOCTYPE forbidden [<!ENTITY hidden "SECRET_ERK_STRINGS">]>')
            with zipfile.ZipFile(tx_path,'w') as z:
                z.writestr('xl/worksheets/sheet1.xml',raw_tx)
                z.writestr('xl/sharedStrings.xml',f'<sst xmlns="{NS}">'+''.join(f'<si><t>{text}</t></si>' for text in strings)+'</sst>')
            structural.write_text(json.dumps(facts))
            expected = {name:reader.sha(path) for name,path in zip(['erk_SHA256','tx_SHA256','structural_SHA256'],[erk,tx_path,structural])}
            with patch.object(reader,'EXPECTED_ROWS',{'1':1,'2':1,'3':1}), patch.object(reader,'EXPECTED_WELLS',{'1':1,'2':1,'3':1}):
                result = reader.read_benchmark(erk,tx_path,structural,'development',True,expected)
                self.assertEqual(result['sums'][0],[1.0]*22)
                self.assertEqual(result['numeric_cells_converted'],22)
                # A modified source is rejected before any ZIP member is opened.
                with erk.open('ab') as stream: stream.write(b'changed')
                with patch.object(reader.zipfile,'ZipFile',side_effect=AssertionError('Hash gate bypassed')):
                    with self.assertRaisesRegex(reader.CORE.AccessError,'SOURCE_PIN'):
                        reader.read_benchmark(erk,tx_path,structural,'development',True,expected)


if __name__ == '__main__': unittest.main()
