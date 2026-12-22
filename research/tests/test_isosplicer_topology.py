"""Table/topology conformance uses synthetic genes; no LM/SSA or Excel IO."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest
import vhcell

from vhcell.isosplicer_topology import SOURCE_SHA256, selected_functions, topology_from_table

ROOT = Path(vhcell.__file__).resolve().parents[2]
SOURCE = ROOT/'artifacts/isosplicer_source_v1/model/isosplicer.py'


def table(strand='+', duplicate=False):
    rows=[{'Feature':'gene','Start':100,'End':500,'Strand':strand,'transcript_id':'NA'}]
    for transcript, intervals in [('NM_000001.1',[(100,200),(300,500)]),
                                  ('NR_000002.1',[(100,200),(220,260),(300,500)])]:
        for start,end in intervals:
            if strand=='-':start,end=600-end,600-start
            rows.append({'Feature':'exon','Start':start,'End':end,'Strand':strand,'transcript_id':transcript})
    if duplicate:rows.append(dict(rows[1]))
    return pd.DataFrame(rows)


def test_only_selected_function_definitions_execute():
    source=b'''raise AssertionError("top level must never execute")
import package_that_does_not_exist

def getGeneData(*args): return 1

def getIsoforms(*args): return 2

def getSpliceSiteIdx(*args): return 3

def getAllowedSplicePairs(*args): return 4

def index_to_letter(*args): return 5
'''
    namespace,identity=selected_functions(source,expected_sha256=hashlib.sha256(source).hexdigest())
    assert namespace['getGeneData']()==1
    assert identity['selected_function_count']==5
    assert identity['top_level_imports_executed']==0
    with pytest.raises(ValueError,match='identity'):
        selected_functions(source,expected_sha256='0'*64)


@pytest.mark.parametrize('change',[b'\ngetGeneData = 1\n', b'\ndef getGeneData(*args): return 8\n'])
def test_duplicate_or_shadowed_selected_names_fail_closed(change):
    source=b'\n'.join(f'def {name}(*args): pass'.encode() for name in
        ['getGeneData','getIsoforms','getSpliceSiteIdx','getAllowedSplicePairs','index_to_letter'])+change
    with pytest.raises(ValueError):selected_functions(source,expected_sha256=hashlib.sha256(source).hexdigest())


@pytest.fixture
def native_source():
    if not SOURCE.exists():pytest.skip('Pinned source cache is remote; synthetic source tests remain standalone')
    raw=SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SOURCE_SHA256
    return raw


@pytest.mark.parametrize('strand',['+','-'])
@pytest.mark.parametrize('duplicate',[False,True])
def test_exact_source_functions_match_independent_skip_exon_topology(native_source,strand,duplicate):
    frame=table(strand,duplicate)
    before=frame.copy(deep=True)
    checked=topology_from_table(native_source,frame,gene_id='TOY')
    pd.testing.assert_frame_equal(frame,before)
    assert checked['gene_length_nt']==400
    assert checked['sites_nt']==[100,120,160,200]
    assert checked['site_labels']==['A','a','B','b']
    assert checked['isoform_label_sets']==[['A','a','B','b'],['A','b']]
    assert checked['allowed_splice_pairs']==[['A','a'],['A','b'],['B','b']]
    assert checked['defined_species']==['m_TOY_AaBb','m_TOY_Ab']
    assert checked['source_read_excel_replacement']['calls']==2
    assert checked['source_read_excel_replacement']['actual_Excel_IO_calls']==0
    assert checked['native_engine_or_SSA_calls']==0
    assert checked['source_mRNA_volume_L'] > 0


@pytest.mark.parametrize('change',['missing_column','two_genes','mixed_strand','outside_gene','invalid_coordinate','bad_feature','missing_transcript'])
def test_invalid_consumed_table_is_rejected_before_source_call(native_source,change):
    frame=table()
    if change=='missing_column':frame=frame.drop(columns='Start')
    if change=='two_genes':frame=pd.concat([frame,frame.iloc[[0]]],ignore_index=True)
    if change=='mixed_strand':frame.loc[1,'Strand']='-'
    if change=='outside_gene':frame.loc[1,'Start']=99
    if change=='invalid_coordinate':frame.loc[1,'End']=float('nan')
    if change=='bad_feature':frame.loc[1,'Feature']='CDS'
    if change=='missing_transcript':frame.loc[1,'transcript_id']='NA'
    with pytest.raises(ValueError):topology_from_table(native_source,frame,gene_id='TOY')
