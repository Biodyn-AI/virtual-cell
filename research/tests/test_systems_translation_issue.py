"""Synthetic-only tests for authorized input fields, clocks and alignment."""
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.systems_translation_issue import align_response, align_direct, clock_table, validate_prior


def test_symbols_and_orientation():
    genes=['A','B','C']
    design={'genes':['C','D','B'],'minutes':[1440]}
    responses=dict(genes=design['genes'],minutes=[1440],log2fc=np.array([[-.2],[1.],[2.]]))
    values=align_response(genes,design,responses)
    np.testing.assert_array_equal(values,[np.nan,2.,-.2])
    bad=[{'log2fc':responses['log2fc'].T},{'minutes':[60]},{'genes':['D','C','B']},
         {'valid':np.zeros((3,1),bool)}]
    for fields in bad:
        with pytest.raises(ValueError):
            align_response(genes,design,responses|fields)
    with pytest.raises(ValueError):
        align_response(['A','A'],design,responses)


def test_direct_clock_uses_24h_only():
    packet=dict(genes=['C','A'],minutes=[0,60,1440,2880],
                protein=np.array([[0,0],[1,2],[-1,3],[7,9]],float))
    np.testing.assert_array_equal(align_direct(['A','B','C'],packet,['C','A']),[3,0,-1])
    for fields in ({'genes':['A','C']},{'minutes':[0,60,1440,1440]},
                   {'protein':packet['protein'].T}):
        with pytest.raises(ValueError):
            align_direct(['A','B','C'],packet|fields,['C','A'])


def test_extended_lookup_and_concordance():
    evidence=SimpleNamespace(catalog={'A':0,'B':0,'C':0},spans={'A':2000,'C':400000},
                             rna_minutes={'A':300},protein_minutes={'C':42},demand={'A':4.,'C':1.})
    c,labels=clock_table(evidence,['A','B','C'],['A','B'])
    np.testing.assert_array_equal(c.delay,[3,10,120])
    np.testing.assert_array_equal(c.rna,[300,240,240])
    np.testing.assert_array_equal(c.protein,[1440,1440,42])
    np.testing.assert_array_equal(labels['modeled'],[True,True,False])
    np.testing.assert_array_equal(labels['demand'],[True,False,True])
    rows=[dict(gene='A',delay_min='3',rna_half_min='300',protein_half_min='1440',
               mass_fraction='1',span_known='True',rna_measured='True',protein_measured='False'),
          dict(gene='B',delay_min='10',rna_half_min='240',protein_half_min='1440',
               mass_fraction='0',span_known='False',rna_measured='False',protein_measured='False')]
    validate_prior(evidence,rows)
    with pytest.raises(ValueError):
        validate_prior(evidence,[rows[0]|{'rna_measured':'False'},rows[1]])
    with pytest.raises(ValueError):
        validate_prior(evidence,[rows[0],rows[0]])
