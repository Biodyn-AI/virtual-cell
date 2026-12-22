"""Preserve coding identity and separate transcript and gene membership."""
import numpy as np
import pytest
from scripts import systems_reference_genes as hg


def entry(name,old='',group='protein-coding gene'):
    return dict(symbol=name,prev_symbol=old,locus_group=group,status='Approved')


def test_conflicting_previous_current_names_and_cross_species_duplicates():
    rows = [entry('A','B|L|OU|X'),entry('B','OU'),entry('L',group='non-coding RNA'),entry('C')]
    lists = [['A','A','X','L','B','OU'],['X','B'],['A','A','C']]
    flags,reasons = hg.membership(rows,np.array(['A','B','C']),lists)
    np.testing.assert_array_equal(flags,[[1,1,1,1],[1,1,0,0],[0,0,1,0]])
    assert reasons['B']==('B','current')
    assert reasons['L']==('','noncoding')
    assert reasons['OU']==('','ambiguous')
    assert reasons['X']==('A','previous')


def test_refuse_shifted_axis_duplicate_identity_or_unknown_list_design():
    rows = [entry('A'),entry('B')]
    groups = [['A'],[],['B']]
    for source,axis,lists in ((rows,['B','A'],groups),(rows*2,['A','B'],groups),
                               (rows,['A','B'],groups[:2])):
        with pytest.raises(ValueError):
            hg.membership(source,np.array(axis),lists)


def test_validate_human_transcripts_and_do_not_assume_shared_identifier_type():
    assert hg.column([('ENST00000000041','A'),('ENST00000000042','A')],2,1,True)==['A','A']
    assert hg.column([('mA','A'),('mB','A')],2,1,False)==['A','A']
    for entries in [[('ENSG00000000041','A')],[('ENST00000000041',None)],[('ENST00000000041','A')]*2]:
        with pytest.raises(ValueError):
            hg.column(entries,len(entries),1,True)
