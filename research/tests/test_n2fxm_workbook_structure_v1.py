"""Manufactured OOXML structure only; original cache and XML remain closed."""
import hashlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest import mock
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('n2_structure',ROOT/'scripts/inspect_n2fxm_workbook_structure_v1.py')
reader=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reader)
M='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
P='http://schemas.openxmlformats.org/package/2006/relationships'


class Manufactured(unittest.TestCase):
    def test_complete_counts_and_fixed_stored_prefix(self):
        rows=['<row r="7"><c r="A7"><v>SECRET_NUMBER</v></c><c r="B7" t="n" s="0"><f t="shared" si="2"/><v>SECRET_CACHE</v></c></row>']
        for index in range(8,12):rows.append('<row r="%d">'%index+''.join('<c t="s"><v>FORBIDDEN</v></c>' for _ in range(13))+'</row>')
        xml=('<worksheet xmlns="'+M+'"><dimension ref="A1:AZ999"/><sheetData>'+''.join(rows)+'</sheetData></worksheet>').encode()
        report=reader.worksheet_structure(xml)
        self.assertEqual((report['stored_rows'],report['stored_cells'],report['formula_cells']),(5,54,1))
        self.assertEqual(report['declared_dimension'],'A1:AZ999')
        self.assertEqual(report['observed_cell_coordinate_bounds'],{'minimum_row':7,'maximum_row':7,'minimum_column':1,'maximum_column':2})
        self.assertEqual(len(report['prefix_rows']),4);self.assertEqual(len(report['prefix_rows'][1]['cells']),12)
        self.assertEqual(report['cell_fields'],list(reader.CELL_FIELDS))
        self.assertIsNone(report['prefix_rows'][0]['cells'][0][1])
        self.assertEqual(report['prefix_rows'][0]['cells'][1][1],'n')
        self.assertEqual(report['prefix_rows'][0]['cells'][1][2],'0')
        self.assertTrue(report['prefix_rows'][0]['cells'][1][3])
        self.assertNotIn('SECRET',reader.encoded(report).decode());self.assertNotIn('FORBIDDEN',reader.encoded(report).decode())

    def test_security_and_reference_order_guards(self):
        def xml(body):return ('<worksheet xmlns="'+M+'">'+body+'</worksheet>').encode()
        for payload in (b'<!DOCTYPE x [<!ENTITY x "secret">]>'+xml('<sheetData/>'),
                b'\xff\xfe<\x00x\x00/\x00>\x00',xml('<row r="1"/>'),xml('<sheetData/><sheetData/>'),
                xml('<sheetData><row r="2"/><row r="1"/></sheetData>'),
                xml('<sheetData><row r="1"><c r="B1"/><c r="A1"/></row></sheetData>'),
                xml('<sheetData><row r="1"><c r="A2"/></row></sheetData>')):
            with self.assertRaises((ValueError,reader.expat.ExpatError)):reader.worksheet_structure(payload)

    def test_workbook_names_and_internal_relationships(self):
        book=('<workbook xmlns="'+M+'" xmlns:r="'+R+'"><sheets><sheet name="A &amp; B" sheetId="1" r:id="rId1"/></sheets></workbook>').encode()
        rels=('<Relationships xmlns="'+P+'"><Relationship Id="rId1" Type="'+R+'/worksheet" Target="worksheets/sheet1.xml"/></Relationships>').encode()
        self.assertEqual(reader.workbook_sheets(book)[0]['name'],'A & B')
        self.assertEqual(reader.workbook_relationships(rels)[0]['Target'],'worksheets/sheet1.xml')

    def test_only_selected_members_opened_and_hash_before_XML(self):
        parts={'xl/workbook.xml':('<workbook xmlns="'+M+'" xmlns:r="'+R+'"><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>').encode(),
            'xl/_rels/workbook.xml.rels':('<Relationships xmlns="'+P+'"><Relationship Id="rId1" Type="'+R+'/worksheet" Target="worksheets/sheet1.xml"/></Relationships>').encode(),
            'xl/worksheets/sheet1.xml':('<worksheet xmlns="'+M+'"><sheetData><row r="1"><c r="A1"><v>closed</v></c></row></sheetData></worksheet>').encode(),
            'xl/sharedStrings.xml':b'NOT XML AND MUST NEVER OPEN'}
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,payload in parts.items():archive.writestr(name,payload)
        index=[]
        with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:
            for info in archive.infolist():index.append({'name':info.filename,'method':info.compress_type,'compressed_bytes':info.compress_size,
                'uncompressed_bytes':info.file_size,'CRC32':info.CRC,'uncompressed_sha256':hashlib.sha256(parts[info.filename]).hexdigest()})
        original=zipfile.ZipFile.open;opened=[]
        def selective(archive,name,*args,**kwargs):
            key=name.filename if hasattr(name,'filename') else name;opened.append(key)
            if key=='xl/sharedStrings.xml':raise AssertionError('SHARED_STRINGS_OPENED')
            return original(archive,name,*args,**kwargs)
        with mock.patch.object(zipfile.ZipFile,'open',selective):
            report=reader.inspect_package(stream.getvalue(),index,expected_sheets=1)
        self.assertEqual(len(report['sheets']),1);self.assertEqual(len(opened),3)
        altered=[dict(row) for row in index];altered[0]['uncompressed_sha256']='0'*64
        with mock.patch.object(reader,'workbook_sheets',side_effect=AssertionError('PARSE_BEFORE_HASH')):
            with self.assertRaises(ValueError):reader.inspect_package(stream.getvalue(),altered,expected_sheets=1)

    def test_no_character_data_callback_or_result_subset(self):
        original=reader.expat.ParserCreate;created=[]
        def factory(*args,**kwargs):
            parser=original(*args,**kwargs);created.append(parser);return parser
        with mock.patch.object(reader.expat,'ParserCreate',factory):
            reader.worksheet_structure(('<worksheet xmlns="'+M+'"><sheetData/></worksheet>').encode())
        self.assertIsNone(created[0].CharacterDataHandler)
        rows=''.join('<row r="%d">'%r+''.join('<c r="%s%d" t="n" s="0"><f/><v>closed</v></c>'%(chr(65+c),r) for c in range(12))+'</row>' for r in range(1,5))
        full=reader.worksheet_structure(('<worksheet xmlns="'+M+'"><sheetData>'+rows+'</sheetData></worksheet>').encode())
        forecast={'passed':True,'failure':None,'structure':{'sheets':[full]*6}}
        self.assertLess(len(reader.encoded(forecast)),24576)
        self.assertTrue(reader.parse_json(reader.bounded_result(forecast))['passed'])
        report={'passed':True,'failure':None,'structure':{'sheets':['\x00'*512]*96}}
        saved=reader.parse_json(reader.bounded_result(report))
        self.assertFalse(saved['passed']);self.assertIsNone(saved['structure']);self.assertEqual(saved['failure']['code'],'RESULT_CAP')


if __name__=='__main__':unittest.main()
