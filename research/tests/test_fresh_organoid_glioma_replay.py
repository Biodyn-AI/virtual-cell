import io
import sys
from pathlib import Path
from openpyxl import Workbook
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_glioma_replay import physical_rows


def test_xml_reader_resolves_the_selected_sheet_and_preserves_blank_offsets():
    w=Workbook();w.active.title='Info';sheet=w.create_sheet('Independent')
    sheet.append(['Target',None,'G523','G549']);sheet.append(['GENE',None,-3.5,2])
    output=io.BytesIO();w.save(output)
    assert list(physical_rows(output.getvalue(),'Independent'))==[{1:'Target',3:'G523',4:'G549'},{1:'GENE',3:-3.5,4:2}]


def test_shared_strings_retain_rich_text_fragments():
    import zipfile
    w=Workbook();w.active['A1']='ABC';raw=io.BytesIO();w.save(raw);out=io.BytesIO()
    with zipfile.ZipFile(raw) as before,zipfile.ZipFile(out,'w') as after:
        for name in before.namelist():
            content=before.read(name)
            if name=='xl/worksheets/sheet1.xml':content=content.replace(b't="inlineStr"><is><t>ABC</t></is>',b't="s"><v>0</v>')
            after.writestr(name,content)
        after.writestr('xl/sharedStrings.xml','<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><r><t>A</t></r><r><t>BC</t></r></si></sst>')
    assert list(physical_rows(out.getvalue(),'Sheet'))==[{1:'ABC'}]
