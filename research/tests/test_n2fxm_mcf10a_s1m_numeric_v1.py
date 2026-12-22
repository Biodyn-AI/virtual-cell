"""Manufactured-only checks; the accepted workbook/cache is never opened here."""
from fractions import Fraction
import hashlib
import importlib.util
import io
from pathlib import Path
import zipfile
import zlib
from unittest.mock import Mock
from xml.sax.saxutils import escape

import pytest

PATH=Path(__file__).resolve().parents[1]/'scripts/inspect_n2fxm_mcf10a_s1m_numeric_v1.py'
spec=importlib.util.spec_from_file_location('n2_numeric',PATH)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)


def worksheet(changes=None,broken=None):
    changes=changes or {};rows=[]
    for row in range(4,115):
        cells=['<c r="A%d" t="n"><v>OUTSIDE_VALUE_CLOSED</v></c>'%row]
        for index,column in enumerate('HIJKLMN'):
            address=column+str(row)
            token=changes.get(address,(str(row-4),'1000','10','200','2','.2','.01')[index])
            markup='<c r="%s" s="0" t="n"><v>%s</v></c>'%(address,escape(token))
            if address=='H4' and broken:
                markup={'formula':markup.replace('<v>','<f>PRIVATE_FORMULA</f><v>'),
                        'missing_cache':markup.replace('<v>0</v>',''),
                        'duplicate_cache':markup.replace('</v>','</v><v/>'),
                        'wrong_type':markup.replace('t="n"','t="s"'),
                        'wrong_row':markup.replace('r="H4"','r="H5"')}[broken]
            cells.append(markup)
        rows.append('<row r="%d">%s</row>'%(row,''.join(cells)))
    return ('<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData>'+''.join(rows)+'<row r="118"><c r="H118" t="n"><v>OTHER_COHORT_CLOSED</v></c></row>'
            '</sheetData></worksheet>').encode()


def package(payload):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('xl/worksheets/sheet5.xml',payload)
        archive.writestr('xl/sharedStrings.xml',b'UNSELECTED_SST_MUST_NOT_OPEN')
    return stream.getvalue()


def fake_cache(tmp_path,payload):
    (tmp_path/'source_data.xlsx').write_bytes(package(payload))
    (tmp_path/'manifest.json').write_bytes(b'opaque synthetic manifest')
    (tmp_path/'inventory.json').write_bytes(b'opaque synthetic inventory')
    expected={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mode':384}
              for p in tmp_path.iterdir()}
    snapshot=lambda cache:{'path':str(cache),'files':expected,'logical_bytes':sum(x['bytes'] for x in expected.values()),'allocated_bytes':0}
    with zipfile.ZipFile(tmp_path/'source_data.xlsx') as archive:
        info=archive.getinfo('xl/worksheets/sheet5.xml')
        member={'name':info.filename,'uncompressed_bytes':len(payload),'compressed_bytes':info.compress_size,
                'method':info.compress_type,'CRC32':zlib.crc32(payload),'uncompressed_sha256':hashlib.sha256(payload).hexdigest()}
    return expected,snapshot,member


def test_complete_lossless_grid_and_selected_text_only():
    payload=worksheet({'H4':'-0.0','I4':'+001.20e+2'})
    projection=reader.project_numeric(payload)
    assert projection['cells']==777 and projection['rows_count']==111
    assert projection['rows'][0]==['4',['-0.0','+001.20e+2','10','200','2','.2','.01'],[0]*7]
    assert projection['numeric_validation_passed'] is True
    assert projection['metadata']['type_counts']==[['n',777]]
    assert projection['metadata']['style_counts']==[['0',777]]
    assert projection['metadata']['formula_cells']==0 and projection['metadata']['cached_cells']==777
    assert len(projection['metadata']['all_selected_attributes_sha256'])==64
    assert 'OUTSIDE_VALUE' not in reader.encoded(projection).decode()
    assert 'OTHER_COHORT' not in reader.encoded(projection).decode()
    # The explicitly stored ratio need not equal the ratio of stored means.
    assert projection['rows'][0][1][5]=='.2'


def test_all_metadata_barriers_precede_any_value_reader():
    for problem in ('formula','missing_cache','duplicate_cache','wrong_type','wrong_row'):
        selected=Mock(side_effect=AssertionError('VALUE_READER_MUST_STAY_CLOSED'))
        with pytest.raises(ValueError):reader.project_numeric(worksheet(broken=problem),value_reader=selected)
        selected.assert_not_called()
    for payload in (b'<!DOCTYPE worksheet [<!ENTITY x "SECRET">]><worksheet/>',
                    worksheet().replace(b'encoding="UTF-8"',b'encoding="ISO-8859-1"')):
        with pytest.raises(ValueError):reader.project_numeric(payload)


def test_exact_decimal_issues_all_rows_and_time_order():
    assert reader.decimal_value('+1.0e+2')==(Fraction(100),0)
    assert reader.decimal_value('1e-100')==(Fraction(1,10**100),0)
    for token,issue in (('',1),(' NaN',2),('Inf',2),('٣',2),('1e101',4)):
        assert reader.decimal_value(token)==(None,issue)
    projection=reader.project_numeric(worksheet({'H5':'0','H6':'-1','I4':'','J4':'-2','K4':'NaN','L4':'1e101'}))
    assert projection['numeric_validation_passed'] is False and len(projection['rows'])==111
    assert projection['rows'][0][1][1]=='' and projection['rows'][0][2][1]==1
    assert projection['columns'][1]['minimum'] is None
    assert projection['columns'][2]['negative_rows']==1
    assert projection['time_order']['strictly_increasing'] is False
    assert projection['time_order']['nonincreasing_adjacent_rows']==[['4','5'],['5','6']]
    with pytest.raises(ValueError):reader.project_numeric(worksheet({'I4':'1'*129}))


def test_all_cache_files_and_member_authenticated_before_xml(tmp_path):
    payload=worksheet();expected,snapshot,member=fake_cache(tmp_path,payload)
    projector=Mock(side_effect=AssertionError('XML_PARSE_MUST_STAY_CLOSED'))
    poison={k:dict(v) for k,v in expected.items()};poison['inventory.json']['sha256']='0'*64
    result=reader.inspect_sources(tmp_path,lambda _:dict(snapshot(tmp_path),files=poison),expected_files=expected,member=member,projector=projector)
    assert result['passed'] is False and result['projection_completed'] is False
    projector.assert_not_called()
    result=reader.inspect_sources(tmp_path,snapshot,expected_files=expected,member=dict(member,uncompressed_sha256='0'*64),projector=projector)
    assert result['passed'] is False;projector.assert_not_called()
    # Only sheet5 may be opened, even though the package contains an SST member.
    opened=[];original=zipfile.ZipFile.open
    def selective(self,name,*args,**kwargs):
        opened.append(name.filename if hasattr(name,'filename') else name)
        return original(self,name,*args,**kwargs)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(zipfile.ZipFile,'open',selective)
        good=reader.inspect_sources(tmp_path,snapshot,expected_files=expected,member=member)
    assert good['passed'] is True and opened==['xl/worksheets/sheet5.xml']


def test_full_width_forecast_false_cap_and_source_preservation(tmp_path):
    changes={c+str(r):('1'*128 if c!='H' else f'{r-4:03d}.'+'0'*124) for r in range(4,115) for c in 'HIJKLMN'}
    projection=reader.project_numeric(worksheet(changes))
    assert projection['numeric_validation_passed'] is True
    assert len(reader.encoded(projection))<120000
    escaped=reader.project_numeric(worksheet({c+str(r):'\t'*128 for r in range(4,115) for c in 'HIJKLMN'}))
    report={'passed':False,'failure':{'code':'NUMERIC_VALIDATION'},'projection':escaped,'projection_completed':True}
    output=reader.read_json(reader.bounded_result(report))
    assert output['passed'] is False and output['projection'] is None
    assert output['failure']['code']=='RESULT_CAP' and output['pre_publication_failure']=={'code':'NUMERIC_VALIDATION'}
    assert len(output['complete_candidate_sha256'])==64
    payload=worksheet();expected,good_snapshot,member=fake_cache(tmp_path,payload);calls=[]
    def changed_after(cache):
        calls.append(1);snap=good_snapshot(cache)
        if len(calls)>1:
            altered={k:dict(v) for k,v in snap['files'].items()};altered['manifest.json']['sha256']='0'*64
            snap=dict(snap,files=altered)
        return snap
    result=reader.inspect_sources(tmp_path,changed_after,expected_files=expected,member=member)
    assert result['passed'] is False and result['projection_completed'] is True
    assert result['all_source_files_unchanged_before_after'] is False and 'source_preservation_failure' in result
