"""Synthetic XLSX only. A ZIP label never gives permission to read a cell."""
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from scripts import systems_viability_trondheim as screen


def pack(parts):
    out = io.BytesIO()
    with ZipFile(out, 'w', compression=ZIP_DEFLATED) as z:
        for path, body in parts.items():
            z.writestr(path, body)
    return out.getvalue()


def workbook(token='9912345.67'):
    return pack({
        'xl/workbook.xml': f'<workbook xmlns:r="r"><sheets><sheet name="{token}" r:id="r1"/></sheets></workbook>',
        'xl/_rels/workbook.xml.rels': '<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>',
        'xl/sharedStrings.xml': f'<sst><si><t>{token}</t></si><si><t>Cell line</t></si><si><t>Dose</t></si></sst>',
        'xl/worksheets/sheet1.xml':
            '<worksheet><dimension ref="A1:G23"/><sheetData><row r="1">'
            '<c r="A1" t="s"><v>1</v></c><c r="B1" t="inlineStr"><is><t>Viability (%)</t></is></c>'
            '<c r="C1" t="s"><v>0</v></c><c r="D1" t="s"><f>hidden()</f><v>2</v></c>'
            f'<c r="E1"><v>{token}</v></c><c r="F1" t="str"><v>Dose</v></c>'
            f'<c r="G1" t="inlineStr"><is><t>Viability {token}</t></is></c></row>'
            '<row r="13"><c r="A13" t="s"><v>2</v></c></row></sheetData></worksheet>',
    })


def test_fail_closed_projection():
    actual = screen.columns(workbook())
    assert actual == [dict(index=1, title=None, dimensions='A1:G23',
                           headings={'A1':'cell line','B1':'viability (%)'})]
    assert actual == screen.columns(workbook('Dose 918273'))
    assert '9912345' not in json.dumps(actual)


def test_archive_ranges_retrieve_only_explicitly_named_table():
    records = {'NO_DO_NOT_READ':'other data', 'Supplementary Data 4.xlsx':workbook()}
    outer = pack(records)
    ranges = []
    def fetch(offset, length):
        ranges.append((offset,offset+length))
        return outer[offset:offset+length]
    key, blob, count = screen.select(len(outer), fetch)
    assert key == 'Supplementary Data 4.xlsx' and blob == records[key]
    assert count==2 and all(start >= len('NO_DO_NOT_READ')+30 for start,end in ranges)



@pytest.mark.parametrize('names',[['Supplementary Data 44.xlsx'],
                                  ['Data4.zip','Supplementary Data 4.txt'],
                                  ['Supplementary Data 4.xlsx','rep/Supplementary Data 4.xlsx']])
def test_ambiguous_stops_at_directory(names):
    raw = pack({k:'disallowed' for k in names})
    with ZipFile(io.BytesIO(raw)) as z:
        first_allowed = z.start_dir
    def directory(start,length):
        assert start >= first_allowed
        return raw[start:start+length]
    with pytest.raises(ValueError,match='identification'):
        screen.select(len(raw),directory)


def test_http_requires_exact_response(monkeypatch):
    class Download(io.BytesIO):
        status, url = 206,screen.URL
        headers = {'ETag':screen.ETAG, 'Content-Range':'bytes 20-23/421070','Content-Length':'4'}
    monkeypatch.setattr(screen,'urlopen',lambda *a, **k: Download(b'mock'))
    assert screen.partial(20,4)==b'mock'
    for k in ('Content-Range','ETag','Content-Length'):
        with monkeypatch.context() as m:
            m.setitem(Download.headers,k,'invalid')
            with pytest.raises(ValueError):
                screen.partial(20,4)
    Download.status = 200
    with pytest.raises(ValueError):
        screen.partial(20,4)


def test_descriptions_are_ignored_and_ambiguous_indices_fail():
    one = {'Supplementary Data/Supplementary_Data4_hidden_suffix.xlsx':b'opaque',
           'Supplementary_Data41_other.xlsx':b'ignore'}
    raw = pack(one)
    name,blob,count = screen.select(len(raw), lambda p,n: raw[p:p+n])
    assert 'hidden' not in name and blob==b'opaque' and count==2
    raw = pack({**one,'copy/Supplementary_Data4_other.xlsx':b'opaque'})
    with pytest.raises(ValueError,match='identification'):
        screen.select(len(raw), lambda p,n: raw[p:p+n])
