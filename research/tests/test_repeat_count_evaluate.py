"""Confirm equal mixing, paired effects and inclusion of the historical nominee."""
import numpy as np
import pytest

from scripts.repeat_count_evaluate import library, summarize


def test_equal_mixtures_and_full_previous_field():
    models = {'stable_direct':.2,'stable_poisson':.4,'spectrum_direct':.6,'spectrum_poisson':.8}
    field = library(models,.1)
    assert field['direct']==pytest.approx(.4)
    assert field['poisson']==pytest.approx(.6)
    assert field['direct_population']==pytest.approx(.25)
    assert field['poisson_population']==pytest.approx(.35)
    old = np.array([[.3,.1],[.5,.1],[.2,.1]])
    output = summarize([field]*3,old,['rival','population'])
    assert len(output['ablation'])==4 and len(output['field'])==8
    for name in output['ablation']:
        assert output['ablation'][name]['winner']==name.replace('poisson','direct')
        assert output['ablation'][name]['gain']<0
    assert output['field']['direct']['winner']=='population'
    assert output['field']['direct']['gain']==pytest.approx(-.3)
    with pytest.raises(ValueError):
        summarize([field]*3,old+.04,['rival','population'])
