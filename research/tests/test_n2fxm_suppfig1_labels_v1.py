"""Manufactured whole-sheet metadata/string projection; original XML stays closed."""
import hashlib
import importlib.util
import io
from pathlib import Path
import runpy
import unittest
from unittest import mock
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('supp_labels',ROOT/'scripts/inspect_n2fxm_suppfig1_labels_v1.py')
reader=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(reader)
OLD=ROOT/'scripts/inspect_n2fxm_label_headers_v1.py'
assert hashlib.sha256(OLD.read_bytes()).hexdigest()=='1b3d8b3f9837729ba1323a6d9d104c3552b13a24558a56363b750bd1f893b81c'
PURE=runpy.run_path(str(OLD),run_name='__manufactured_pure_helpers__')
HELPERS={key:PURE[key] for key in ('parse_xml','read_referenced_strings')}
M='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
def worksheet(body):return ('<worksheet xmlns="'+M+'"><sheetData>'+body+'</sheetData></worksheet>').encode()
def sst(body):return ('<sst xmlns="'+M+'">'+body+'</sst>').encode()


class Manufactured(unittest.TestCase):
    def test_whole_sheet_sparse_layout_masks_and_late_cohort(self):
        raw=worksheet('<row r="1"><c r="H1" t="s" s="1"><v>0</v></c><c r="I1" t="n"><v>NUMERIC_POISON</v></c></row>'
            '<row r="2"/><row r="7"><c r="H7" t="inlineStr"><is><t> </t></is></c></row>'
            '<row r="100"><c r="H100" t="s"><v>1</v></c><c r="I100" t="str"><v>48 h</v></c></row>')
        first=reader.scan_sheet(raw,HELPERS['parse_xml'])
        self.assertEqual(first['rows'],[['1',[['H1','s',2],['I1','n',2]]],['2',[]],['7',[['H7','inlineStr',4]]],['100',[['H100','s',2],['I100','str',2]]]])
        self.assertEqual(first['counts'],{'stored_rows':4,'stored_cells':5,'string_cells':4,'formula_cells':0,
            'type_counts':[['inlineStr',1],['n',1],['s',2],['str',1]]})
        report=reader.inspect_parts(raw,sst('<si><t>first</t></si><si><t>later cohort</t></si>'),HELPERS,first['counts'])
        self.assertEqual(report['labels'][2]['row_ordinal'],4);self.assertEqual(report['labels'][2]['address'],'H100')
        self.assertEqual(report['referenced_shared_strings'][1]['text'],'later cohort')
        self.assertNotIn('POISON',reader.encoded(report).decode())

    def test_numeric_callback_exclusion_and_metadata_formula_barrier(self):
        observed=[]
        def parse(payload,start,end):
            class Proxy:
                def __init__(self,p):object.__setattr__(self,'parser',p)
                def __getattr__(self,key):return getattr(self.parser,key)
                def __setattr__(self,key,value):
                    if key=='CharacterDataHandler' and value is not None:
                        callback=value
                        def audit(text):observed.append(text);callback(text)
                        value=audit
                    setattr(self.parser,key,value)
            HELPERS['parse_xml'](payload,lambda tag,attrs,parents,p:start(tag,attrs,parents,Proxy(p)),
                lambda tag,parents,p:end(tag,parents,Proxy(p)))
        raw=worksheet('<row><c t="n"><v>DO_NOT_CALLBACK</v></c><c t="str"><v>literal 9</v></c></row>')
        first=reader.scan_sheet(raw,parse)
        self.assertEqual(observed,[])
        reader.inspect_parts(raw,sst('<si><t>unused</t></si>'),{**HELPERS,'parse_xml':parse},first['counts'])
        self.assertEqual(''.join(observed),'literal 9')
        formula=worksheet('<row><c t="str"><v>DO_NOT_CALLBACK</v><f>closed</f></c></row>')
        observed.clear()
        with self.assertRaises(ValueError):reader.inspect_parts(formula,sst('<si/>'),{**HELPERS,'parse_xml':parse},{})
        self.assertEqual(observed,[])

    def test_repeated_indices_empty_rich_strings_and_no_semantic_classification(self):
        raw=worksheet('<row><c t="s"><v>00</v></c><c t="s"><v>0</v></c><c t="inlineStr"><is/></c>'
            '<c t="inlineStr"><is><t>A</t><r><t>B</t></r><rPh><t>PHONETIC_POISON</t></rPh></is></c></row>')
        counts=reader.scan_sheet(raw,HELPERS['parse_xml'])['counts']
        report=reader.inspect_parts(raw,sst('<si><t>12.5</t></si><si><t>UNREFERENCED</t></si>'),HELPERS,counts)
        self.assertEqual([x['source_index_token'] for x in report['labels'][:2]],['00','0'])
        self.assertEqual(report['referenced_shared_strings'],[{'index':0,'text':'12.5'}])
        self.assertEqual([x['literal_text'] for x in report['labels'][2:]],['','AB'])
        self.assertFalse(report['semantic_classification_performed'])
        self.assertNotIn('POISON',reader.encoded(report).decode());self.assertNotIn('UNREFERENCED',reader.encoded(report).decode())
        with self.assertRaises(ValueError):reader.inspect_parts(raw,sst('<si/>'),HELPERS,{**counts,'stored_rows':99})

    def test_both_member_hashes_before_any_parse_and_exact_open_scope(self):
        parts={'xl/worksheets/sheet5.xml':worksheet('<row><c t="s"><v>0</v></c></row>'),
            'xl/sharedStrings.xml':sst('<si><t>cohort</t></si>'),'xl/worksheets/sheet6.xml':b'OTHER_SHEET_POISON'}
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,payload in parts.items():archive.writestr(name,payload)
        index=[]
        with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:
            for info in archive.infolist():index.append({'name':info.filename,'method':info.compress_type,'compressed_bytes':info.compress_size,
                'uncompressed_bytes':info.file_size,'CRC32':info.CRC,'uncompressed_sha256':hashlib.sha256(parts[info.filename]).hexdigest()})
        counts={'stored_rows':1,'stored_cells':1,'string_cells':1,'formula_cells':0,'type_counts':[['s',1]]}
        original=zipfile.ZipFile.open;opened=[]
        def selective(archive,name,*args,**kwargs):
            key=name.filename if hasattr(name,'filename') else name;opened.append(key)
            if key.endswith('sheet6.xml'):raise AssertionError('OTHER_SHEET_OPENED')
            return original(archive,name,*args,**kwargs)
        with mock.patch.object(zipfile.ZipFile,'open',selective):
            report=reader.project_workbook(stream.getvalue(),index,HELPERS,counts)
        self.assertEqual(opened,['xl/worksheets/sheet5.xml','xl/sharedStrings.xml']);self.assertEqual(report['counts'],counts)
        bad=[dict(x) for x in index];bad[1]['uncompressed_sha256']='0'*64
        with mock.patch.object(reader,'inspect_parts',side_effect=AssertionError('PARSE_BEFORE_SST_HASH')):
            with self.assertRaises(ValueError):reader.project_workbook(stream.getvalue(),bad,HELPERS,counts)

    def test_complete_metadata_forecast_and_prior_failure_overflow(self):
        rows=[]
        for r in range(1,454):
            cells=8 if r<=9 else 7
            rows.append([str(r),[[chr(65+c)+str(r),'n',2] for c in range(cells)]])
        self.assertEqual(sum(len(row[1]) for row in rows),3180)
        forecast={'passed':True,'failure':None,'projection':{'rows':rows,'labels':[],'referenced_shared_strings':[]}}
        self.assertLess(len(reader.encoded(forecast))+10000,81920)
        earlier={'type':'ValueError','code':'EARLIER_FAILURE'}
        overflow={'passed':False,'failure':earlier,'projection':{'rows':['\x00'*512]*128}}
        saved=reader.parse_json(reader.bounded_result(overflow))
        self.assertFalse(saved['passed']);self.assertIsNone(saved['projection']);self.assertEqual(saved['pre_publication_failure'],earlier)


if __name__=='__main__':unittest.main()
