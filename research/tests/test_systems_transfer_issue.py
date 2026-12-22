import numpy as np
import pytest
from scripts.systems_transfer_issue import reference, split_labs, variants, aligned


def test_whole_laboratories_are_excluded_together():
    labs = {'GSE33538':'Weizmann','GSE53405':'Weizmann','GSE69822':'Kiselev'}
    assert split_labs('Weizmann', labs)==(['GSE69822'],['GSE33538','GSE53405'])
    assert split_labs('Kiselev', labs)==(['GSE33538','GSE53405'],['GSE69822'])
    with pytest.raises(ValueError):
        split_labs('Unknown', labs)


def test_alignment_and_interpolation_never_use_query_responses():
    genes = ['C','B','A']
    times = [10,20]
    y = np.array([[0,1.],[2.,np.nan],[np.nan,np.nan]])
    target = np.array(['A','B','C'])
    row = aligned(genes,times,y,target)
    forecasts = reference([row],target,np.array([5,15,30]))
    np.testing.assert_array_equal(forecasts['linear'],[[0,0,0],[1,2,2],[0,.5,1]])
    assert np.all(forecasts['zero']==0)
    np.testing.assert_array_equal(forecasts['linear_25'],forecasts['linear']/4)
    with pytest.raises(ValueError):
        aligned(genes,times,y,['C','X'])


def test_frozen_joint_and_ablations_exact():
    keys = ('inverse','forest','mixture','uncoupled','plain_forest','common_half')
    predictions = {k:np.full((2,4),i,dtype=float) for i,k in enumerate(keys)}
    extra = variants(predictions)
    assert np.all(extra['joint']==1.)
    assert np.all(extra['omit_forest']==1.)
    assert np.all(extra['replace_inverse']==2.)
    assert len(extra)==7
