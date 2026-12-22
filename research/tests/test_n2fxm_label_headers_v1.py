"""Manufactured mechanical string projections; original workbook remains closed."""
import hashlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest import mock
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('n2_labels',ROOT/'scripts/inspect_n2fxm_label_headers_v1.py')
reader=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(reader)
M='http://schemas.openxmlformats.org/spreadsheetml/2006/main'


def worksheet(body):return ('<worksheet xmlns="'+M+'"><sheetData>'+body+'</sheetData></worksheet>').encode()
def sst(body):return ('<sst xmlns="'+M+'">'+body+'</sst>').encode()


class Manufactured(unittest.TestCase):
    def observer(self):
        original=reader.expat.ParserCreate;calls=[];parsers=[]
        class Proxy:
            def __init__(self,parser):object.__setattr__(self,'parser',parser);object.__setattr__(self,'number',len(parsers));parsers.append(self)
            def __getattr__(self,key):return getattr(self.parser,key)
            def __setattr__(self,key,value):
                if key=='CharacterDataHandler' and value is not None:
                    callback=value
                    def observed(text):calls.append((self.number,text));callback(text)
                    value=observed
                setattr(self.parser,key,value)
        return lambda *a,**k:Proxy(original(*a,**k)),calls

    def test_fixed_stored_rows_all_columns_literal_types(self):
        raw=worksheet('<row r="7"><c r="A7" t="n"><v>NUMERIC_POISON</v></c><c r="AZ7" t="s"><v>02</v></c>'
            '<c r="BA7" t="str"><v>5 min</v></c><c r="BB7" t="inlineStr"><is><t xml:space="preserve"> A </t><r><t>B</t></r><rPh><t>PHONETIC_POISON</t></rPh></is></c></row>'
            '<row r="9"><c t="inlineStr"><is/></c></row><row r="20"><c t="s"><v>2</v></c></row>'
            '<row r="21"><c t="str"><v>LATE_ROW_POISON</v></c></row>')
        selected=reader.select_worksheet(raw);self.assertEqual(len(selected),5)
        factory,calls=self.observer()
        with mock.patch.object(reader.expat,'ParserCreate',side_effect=factory):values=reader.read_selected_cells(raw,selected)
        self.assertNotIn('POISON',''.join(text for _,text in calls))
        self.assertEqual(values[0]['address'],'AZ7');self.assertEqual(values[0]['source_index_token'],'02')
        self.assertEqual(values[0]['shared_string_index'],2);self.assertEqual(values[1]['literal_text'],'5 min')
        self.assertEqual(values[2]['literal_text'],' A B');self.assertEqual(values[3]['literal_text'],'')
        self.assertEqual([row['row_ordinal'] for row in values],[1,1,1,2,3])
        text=reader.encoded(values).decode();self.assertNotIn('POISON',text)

    def test_selected_formula_fails_before_any_character_callback(self):
        raw=worksheet('<row><c t="str"><v>PRECEDED_FORMULA</v><f>FORMULA_POISON</f></c></row>')
        with self.assertRaises(ValueError):reader.select_worksheet(raw)
        # A formula outside the mechanical selection stays uncollected.
        self.assertEqual(reader.select_worksheet(worksheet('<row><c t="n"><f>closed</f><v>closed</v></c></row>')),[])

    def test_SST_two_passes_callback_only_for_selected_text(self):
        raw=sst('<si><t>label 0</t></si><si><t>UNREFERENCED_POISON</t></si>'
            '<si><t xml:space="preserve"> x </t><r><t>y</t></r><rPh><t>PHONETIC_POISON</t></rPh></si>')
        factory,calls=self.observer()
        with mock.patch.object(reader.expat,'ParserCreate',side_effect=factory):
            chosen=reader.read_referenced_strings(raw,{0,2})
        self.assertEqual(chosen,[{'index':0,'text':'label 0'},{'index':2,'text':' x y'}])
        self.assertTrue(calls);self.assertTrue(all(number==1 for number,_ in calls))
        self.assertNotIn('POISON',''.join(text for _,text in calls))
        with self.assertRaises(ValueError):reader.read_referenced_strings(raw,{3})

    def test_indices_missing_duplicate_and_unsafe_XML(self):
        for token in ('-1',' 1','1.0','NaN','1e2'):
            raw=worksheet('<row><c t="s"><v>'+token+'</v></c></row>')
            with self.assertRaises(ValueError):reader.read_selected_cells(raw,reader.select_worksheet(raw))
        for raw in (worksheet('<row><c t="s"/></row>'),worksheet('<row><c t="s"><v>0</v><v>1</v></c></row>'),
                b'<!DOCTYPE x [<!ENTITY a "closed">]>'+worksheet('<row/>'),b'\xff\xfe<\x00x\x00/\x00>\x00'):
            with self.assertRaises((ValueError,reader.expat.ExpatError)):
                reader.read_selected_cells(raw,reader.select_worksheet(raw))

    def test_package_exact_hash_before_parse_and_only_selected_parts(self):
        parts={'xl/worksheets/sheet1.xml':worksheet('<row><c t="s"><v>0</v></c></row>'),
            'xl/sharedStrings.xml':sst('<si><t>literal 123</t></si>'),'xl/styles.xml':b'NEVER_OPEN'}
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,payload in parts.items():archive.writestr(name,payload)
        index=[]
        with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:
            for info in archive.infolist():index.append({'name':info.filename,'method':info.compress_type,'compressed_bytes':info.compress_size,
                'uncompressed_bytes':info.file_size,'CRC32':info.CRC,'uncompressed_sha256':hashlib.sha256(parts[info.filename]).hexdigest()})
        sheets=[{'name':'Synthetic','part':'xl/worksheets/sheet1.xml'}]
        report=reader.project_labels(stream.getvalue(),index,sheets)
        self.assertEqual(report['selected_cell_count'],1);self.assertEqual(report['referenced_shared_strings'],[{'index':0,'text':'literal 123'}])
        self.assertFalse(report['semantic_header_classification_performed'])
        corrupted=[dict(row) for row in index];corrupted[0]['uncompressed_sha256']='0'*64
        with mock.patch.object(reader,'select_worksheet',side_effect=AssertionError('PARSE_BEFORE_HASH')):
            with self.assertRaises(ValueError):reader.project_labels(stream.getvalue(),corrupted,sheets)
        bad_sst=[dict(row) for row in index];bad_sst[1]['uncompressed_sha256']='0'*64
        with mock.patch.object(reader,'select_worksheet',side_effect=AssertionError('WORKSHEET_PARSE_BEFORE_SST_HASH')):
            with self.assertRaises(ValueError):reader.project_labels(stream.getvalue(),bad_sst,sheets)

    def test_entire_projection_public_cap_and_literal_empty(self):
        original={'type':'ValueError','code':'INJECTED_EARLIER_FAILURE'}
        report={'passed':False,'failure':original,'projection':{'sheets':['\x00'*256]*128}}
        saved=reader.parse_json(reader.bounded_result(report))
        self.assertFalse(saved['passed']);self.assertIsNone(saved['projection']);self.assertEqual(saved['failure']['code'],'RESULT_CAP')
        self.assertEqual(saved['pre_publication_failure'],original)
        self.assertEqual(saved['complete_candidate_sha256'],hashlib.sha256(reader.encoded(report)).hexdigest())
        chosen=reader.read_referenced_strings(sst('<si><t/></si>'),{0})
        self.assertEqual(chosen,[{'index':0,'text':''}])


if __name__=='__main__':unittest.main()
