"""Small design fixtures. No receiving information needed."""
import io
from zipfile import ZipFile

import pytest

from scripts import systems_viability_trondheim_verify as check


def miniature():
    archive = io.BytesIO()
    with ZipFile(archive,'w') as z:
        z.writestr('xl/workbook.xml','<workbook xmlns:r="r"><sheets><sheet name="hidden" r:id="r1"/></sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels','<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr('xl/sharedStrings.xml','<sst><si><t>DrugA</t></si><si><t>other</t></si></sst>')
        z.writestr('xl/worksheets/sheet1.xml',
                   '<worksheet><dimension ref="A1:AA4"/><sheetData><row r="2">'
                   '<c r="A2" t="s"><v>0</v></c><c r="B2" t="s"><v>1</v></c>'
                   '<c r="C2"><v>0</v></c><c r="D2" t="s"><f>hidden</f><v>0</v></c>'
                   '</row></sheetData></worksheet>')
    return archive.getvalue()


def test_size_calculation_and_string_policy():
    assert check.dimensions(miniature())==([{'index':1,'title':None,'dimensions':'A1:AA4',
                                               'headings':{'A2':'druga'}}],108)


def fixtures():
    m = dict(site='Oslo',arm='primary',matrix_id='m',sample='s',origin_group='a',pair_id='p',repeat='')
    singles = []
    for axis in 'ab':
        m['drug_'+axis] = axis
        m['series_'+axis] = axis
        for rank in '123':
            m[axis+rank] = rank
            for replicate in '12':
                singles.append(dict(site='Oslo',arm='primary',series_id=axis,rank=rank,
                                    plate='P',well=axis+rank+replicate,replicate=replicate,dose=rank))
    grid = [dict(site='Oslo',arm='primary',matrix_id='m',i=i,j=j,plate='Q',well=i+j)
            for i in '123' for j in '123']
    return [m],singles,grid


def test_reconstruct_primary_and_fail_closed():
    matrices,singles,targets=fixtures()
    assert check.panel('Oslo',matrices,singles,targets)['targets']==9
    for changes in [{'well':'a11','plate':'P'}, {'j':'2'}]:
        with pytest.raises(ValueError):
            check.panel('Oslo',matrices,singles,[{**targets[0],**changes}]+targets[1:])
    with pytest.raises(ValueError):
        check.panel('Oslo',matrices,[{**singles[0],'dose':'3'}]+singles[1:],targets)
    with pytest.raises(ValueError):
        check.panel('Oslo',matrices,singles,targets[:-1])


def test_replay_does_not_replace_a_changed_review(tmp_path):
    destination=tmp_path/'review.json'
    check.persist(destination,{'synthetic':True},recheck=False)
    initial=destination.read_bytes()
    check.persist(destination,{'synthetic':True},recheck=True)
    with pytest.raises(ValueError):
        check.persist(destination,{'synthetic':False},recheck=True)
    assert destination.read_bytes()==initial
