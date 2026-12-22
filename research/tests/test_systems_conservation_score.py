import numpy as np
import pytest

from scripts.systems_conservation_score import acute, direction, design, inputs


def test_truncate_without_extension_and_require_exact_times():
    sample = (['g'],np.array([15,40,90,180,300]),np.arange(5.)[None])
    g,t,y = acute('GSE69822',sample)
    assert g==['g'] and t.tolist()==[15,40,90] and y.tolist()==[[0,1,2]]
    with pytest.raises(ValueError):
        acute('GSE53405',sample)


def test_direction_reward_for_abstentions_and_strong_response():
    y = np.array([-.5,.2,0.,np.nan,.01])
    p = np.array([-1.,0.,1.,1.,-1.])
    assert direction(y,p,0)==dict(n=3,right=1,flat=1,score=.5)
    assert direction(y,p,.1)==dict(n=2,right=1,flat=1,score=.75)


def test_select_labels_and_all_mixtures_without_changing_individual_index():
    names = ['early','zero','conserved','raw']
    titles,spec,selected = design(names,['conserved','raw','zero'])
    assert titles[:3]==['conserved','raw','zero'] and len(titles)==12
    assert spec[0]==(0,0,1.)
    assert selected==[2,3,1]
    obs,pred,chrom = inputs((np.zeros((2,2)),np.arange(16).reshape(4,2,2),
                            np.array(['X','1'])),selected)
    assert pred[:,0,0].tolist()==[8,12,4]
    with pytest.raises(ValueError):
        design(names,['conserved','absent'])
