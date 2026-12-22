"""Synthetic molecular identity, arm orientation and modality isolation fixtures."""
import io
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import systems_tgfb_reference as ref
from scripts import systems_tgfb_reference_protein as held


def test_coding_roster_previous_names_ambiguous_mappings_and_collisions():
    def row(gene,old,entrez,coding=True):
        return dict(symbol=gene,prev_symbol=old,entrez_id=entrez,status='Approved',
                    locus_group='protein-coding gene' if coding else 'other')
    genes,symbols,ids=ref.catalog([row('A','EARLY|B|NC|OLD','1'),row('B','OLD','2'),row('NC','','2',False)])
    assert list(genes)==['A','B'] and symbols=={'A':'A','B':'B','EARLY':'A'}
    assert ids=={'1':'A'}
    rows=[('EARLY',1.),('A',1.),('B',2.),('OLD',3.),('NC',4.)]
    np.testing.assert_array_equal(ref.align(genes,symbols,rows),[np.nan,2.])
    np.testing.assert_array_equal(ref.align(genes,symbols,[('EARLY',1.),('B',np.inf)]),[1.,np.nan])


def test_rma_day_minus_control_and_invalid_axis():
    def source(day):
        names=['Untreated_Control','TGF_4_hours',day]+['other']*7
        gsm=['GSM'+str(i) for i in range(5825078,5825088)]
        return iter([['!Sample_title',*names],['!Sample_geo_accession',*gsm],
                     ['ID_REF',*gsm],['15_at','2','bad','1.75',*['0']*7],
                     ['77_s_at','BAD'],['!series_matrix_table_end']])
    assert list(ref.boston_rna(source('TGF_day_1')))==[('15',-.25)]
    with pytest.raises(ValueError):
        list(ref.boston_rna(source('TGF_day_2')))


def workbook(mode='rna',incomplete=False):
    """Unselected measurement slots are invalid on purpose."""
    words=['modality','feature_id','time','logFC','adj.P.Val','rna','proteomics','phospho',
           'A','B',*ref.TIMES]
    def field(column,i,word):
        return f'<c r="{column}{i}" t="s"><v>{words.index(word)}</v></c>'
    body=['<row r="1">'+''.join(field(key,1,word) for key,word in zip('ABCDE',words[:5]))+'</row>']
    for modality in ('rna','proteomics','phospho'):
        for time in ref.TIMES:
            for gene in 'AB':
                if incomplete and modality==mode and gene=='B' and time=='24h':
                    continue
                i=len(body)+1
                val=2.5 if time=='24h' and modality==mode else 'UNREADABLE'
                body.append(f'<row r="{i}">'+field('A',i,modality)+field('B',i,gene)+
                            field('C',i,time)+f'<c r="D{i}"><v>{val}</v></c><c r="E{i}"><v>BAD</v></c></row>')
    stream=io.BytesIO()
    with ZipFile(stream,'w') as archive:
        archive.writestr('xl/sharedStrings.xml','<sst>'+''.join(f'<si><t>{w}</t></si>' for w in words)+'</sst>')
        archive.writestr('xl/worksheets/sheet2.xml','<worksheet>'+''.join(body)+'</worksheet>')
    return stream


def test_embl_reads_only_requested_modality_at_24_hours_and_rejects_lost_features():
    assert list(ref.embl(workbook(),'rna'))==[('A',2.5),('B',2.5)]
    assert list(ref.embl(workbook('proteomics'),'protein'))==[('A',2.5),('B',2.5)]
    with pytest.raises(ValueError):
        list(ref.embl(workbook(incomplete=True),'rna'))
    with pytest.raises(ValueError):
        list(ref.embl(workbook(),'phospho'))


def test_wcp_validates_time_and_plex_before_contrasts():
    headings={'A':'Gene.names','B':'Control','E':'4 hours','H':'Day 1'}
    slots={str(i):f'T{i//3}_r{i%3+1}' for i in range(30)}
    assert held.slot_pairs(headings,slots)==[('0','6'),('1','7'),('2','8')]
    with pytest.raises(ValueError):
        held.slot_pairs(headings,{**slots,'6':'T0_r2'})
    with pytest.raises(ValueError):
        held.slot_pairs({**headings,'H':'Day 2'},slots)


def test_raw_three_replication_eligibility_and_orientation():
    def controls(name):
        return {'Gene names':name,'Reverse':'','Potential contaminant':'','Only identified by site':'',
                'Peptides':'2','Unique peptides':'1',
                **{f'Reporter intensity corrected {t} {r}':str(8 if t==2 else 4) for r in 'ABC' for t in range(10)}}
    rows=[controls('A;A'),controls('A;B'),dict(controls('C'),Reverse='+'),
          dict(controls('D'),Peptides='1'),{**controls('E'),'Reporter intensity corrected 2 C':'0'}]
    accepted=dict(held.raw(rows))
    np.testing.assert_array_equal(accepted['A'],[1.,1.,1.])
    assert not {'B','C','D'}&accepted.keys()
    assert 'E' not in accepted or not np.isfinite(accepted['E']).all()


def test_holdout_requires_external_receipt_and_distinct_input_locations(tmp_path):
    with pytest.raises(FileNotFoundError):
        held.require_freeze(tmp_path/'missing.json','f'*64)
    receipt=tmp_path/'issued.json'
    receipt.write_text('{}')
    with pytest.raises(ValueError):
        held.require_freeze(receipt,'0'*64)
    with pytest.raises(PermissionError):
        ref.input_guard(tmp_path/'private/EMBL_EV1.xlsx')('open',('/other/score_only/protein.npz',))


def test_ev1_rejects_non_numeric_d_cells():
    altered=io.BytesIO()
    with ZipFile(workbook()) as source, ZipFile(altered,'w') as destination:
        for name in source.namelist():
            content=source.read(name)
            content=content.replace(b'<c r="D8"><v>2.5</v>',b'<c r="D8" t="s"><v>2</v>')
            destination.writestr(name,content)
    with pytest.raises(ValueError):
        list(ref.embl(altered,'rna'))


def test_boston_workbook_independent_triplicate_contrasts_and_orientation():
    names=['Gene.names','Control','4 hours','Day 1','A']
    codes=[f'T{t}_r{r}' for t in range(10) for r in range(1,4)]
    field=lambda address,value: f'<c r="{address}" t="s"><v>{value}</v></c>'
    columns=[*'BCDEFGHIJKLMNOPQRSTUVWXYZ','AA','AB','AC','AD','AE']
    xml=['<worksheet><sheetData><row>'+''.join(field(k+'1',i) for i,k in enumerate('ABEH'))+'</row>']
    xml.append('<row>'+''.join(field(col+'2',5+i) for i,col in enumerate(columns))+'</row>')
    numbers=''.join(f'<c r="{key}3"><v>{v}</v></c>' for key,v in zip('BCDHIJ',(2,5,7,3,8,5)))
    xml.append('<row>'+field('A3',4)+numbers+'</row></sheetData></worksheet>')
    stream=io.BytesIO()
    with ZipFile(stream,'w') as archive:
        archive.writestr('xl/workbook.xml','''<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>
            <sheet name="WCP" r:id="r1"/></sheets></workbook>''')
        archive.writestr('xl/_rels/workbook.xml.rels','''<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>''')
        archive.writestr('xl/sharedStrings.xml','<sst>'+''.join(f'<si><t>{w}</t></si>' for w in names+codes)+'</sst>')
        archive.writestr('xl/worksheets/sheet1.xml',''.join(xml))
    assert list(held.wcp(stream))==[('A',[1.,3.,-2.])]
