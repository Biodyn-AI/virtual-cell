import numpy as np
import pytest

from scripts.systems_translation_score import extend, fields, tied, collapse


def test_remapping_and_unsupported_gene_zeros():
    curves = np.array([[.2,.3],[.4,.5]])
    x = extend(['a','b','c'],['c','a'],curves)
    np.testing.assert_array_equal(x,[[.3,0.,.2],[.5,0.,.4]])
    with pytest.raises(ValueError):
        extend(['a','b','c'],['c','c'],curves)


def test_matching_direct_forecasts_are_checked_on_the_entire_assay():
    direct = {'zero':np.zeros(2),'601.full':np.array([.3,.2])}
    current = {'zero':np.zeros(2),'new':np.ones(2)}
    assert list(collapse(direct,current))==['zero','601.full','new']
    with pytest.raises(ValueError):
        collapse(direct,{**current,'zero':np.array([.1,0.])})


def test_exact_twins_and_duplicate_pairs():
    forecast = {'zero':np.zeros(3),'translation':np.ones(3),'alias':np.ones(3),
                'rna_0500':.5*np.ones(3)}
    labels,values,aliases = tied(forecast)
    assert aliases==['alias']
    assert labels==['zero','translation','rna_0500']
    group,unique = fields(labels,values,['zero'],['translation','alias','zero','rna_0500'])
    assert len(group['linear'])==1 and group['linear'][0]=='rna_0500'
    assert group['direct']==['zero']
    assert len(group['single'])==2
    assert len(group['conditional'])==5
    # Distinct predictions are the 1/8 grid between 0 and 1.
    assert unique==9
    assert all('translation' not in k for k in group['conditional'])


def test_linear_labels_compare_raw_slopes_separately_from_clipping():
    labels=['zero','rna_1000','clip_0200','translation']
    values=np.arange(12.).reshape(4,3)
    groups,_=fields(labels,values,['zero'],labels)
    assert groups['linear']==['rna_1000']
