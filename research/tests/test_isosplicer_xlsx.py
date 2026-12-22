"""Workbook consumed-field guards use DataFrames only; no engine import/IO."""
import numpy as np
import pandas as pd
import pytest
from vhcell.isosplicer_xlsx import check_consumed_roundtrip, canonical_topology


def frame():
    return pd.DataFrame([{'Feature':'gene','Start':100,'End':500,'Strand':'+','transcript_id':'NA'},
        {'Feature':'exon','Start':100,'End':200,'Strand':'+','transcript_id':'NM_000001.1'},
        {'Feature':'exon','Start':300,'End':500,'Strand':'+','transcript_id':'NM_000001.1'}])


def test_native_pandas_gene_NA_conversion_is_explicit_but_exon_IDs_are_literal():
    original=frame();observed=frame();observed.loc[0,'transcript_id']=np.nan
    checked=check_consumed_roundtrip(original,observed)
    assert checked['gene_NA_to_missing_rows']==[0]
    assert checked['exon_transcript_IDs_unchanged'] is True


@pytest.mark.parametrize('change',['start_shift','end_shift','exon_ID','strand','row_order','missing_column','fractional_coordinate'])
def test_roundtrip_cannot_silently_change_consumed_model_inputs(change):
    original=frame();observed=frame();observed.loc[0,'transcript_id']=np.nan
    if change=='start_shift':observed.loc[1,'Start']+=1
    if change=='end_shift':observed.loc[1,'End']-=1
    if change=='exon_ID':observed.loc[1,'transcript_id']='NM_000001.2'
    if change=='strand':observed.loc[1,'Strand']='-'
    if change=='row_order':observed=observed.iloc[::-1].reset_index(drop=True)
    if change=='missing_column':observed=observed.drop(columns='End')
    if change=='fractional_coordinate':observed['Start']=observed['Start'].astype(float)
    with pytest.raises(ValueError):check_consumed_roundtrip(original,observed)


def test_source_gene_NA_is_not_used_as_an_exon_missing_value_exception():
    observed=frame();observed.loc[0,'transcript_id']=np.nan;observed.loc[1,'transcript_id']=np.nan
    with pytest.raises(ValueError):check_consumed_roundtrip(frame(),observed)


def test_canonical_report_sorts_set_order_without_dropping_duplicate_paths():
    gene={'length':400,'sites':[100,200],'top':['A','a'],'siteidx':{'5P':{100:0},'3P':{200:1}},
        'isoforms':[['A','a'],['A','a']],'allowedSplicePairs':[['A','a']],'mRNAV':1e-21}
    checked=canonical_topology(gene,['m_TOY_Aa','m_TOY_Aa'])
    assert checked['isoform_label_sets']==[['A','a'],['A','a']]
    assert checked['defined_species']==['m_TOY_Aa','m_TOY_Aa']
    assert checked['site_indices']=={'5P':{'100':0},'3P':{'200':1}}
