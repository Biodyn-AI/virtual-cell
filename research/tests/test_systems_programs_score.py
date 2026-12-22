from copy import deepcopy
import numpy as np
import pytest

from scripts.systems_programs_score import (checked_roles, attach, scopes, PAPERS, SERIES,
                                           EXTERNAL, REFERENCE, MEASUREMENT, RNA)


@pytest.mark.parametrize('lab',['Manchester','Weizmann','Kiselev'])
def test_splits_guard_complete_programs_and_input_information(lab):
    keys = sorted(k for k in SERIES if SERIES[k]!=lab)
    held = sorted(set(SERIES)-set(keys))
    r = dict(receiver=lab,held=held,sources=keys,input=RNA,outputs=dict.fromkeys(held),
             models=['tri_zero','tri_transfer'],nominee='tri_transfer',references=REFERENCE,
             count_source='GSE69822' if 'GSE69822' in keys else None,
             manchester=MEASUREMENT if EXTERNAL in keys else None,
             manchester_array='y' if EXTERNAL in keys else None)
    checked_roles(r,lab,'626',2)
    for k,v in [('sources',keys+[held[0]]),('sources',keys[:-1]),('outputs',{}),('receiver','wrong'),
                ('manchester','bad'),('manchester_array','y_counts'),('count_source','invalid'),
                ('models',['tri_transfer','wrong']),('models',['tri_transfer']*2)]:
        altered = deepcopy(r)
        altered[k] = v
        with pytest.raises(ValueError):
            checked_roles(altered,lab,'626',2)
    assert PAPERS['627'][0]=='reg_response'


def test_prediction_scope_changes_only_forecasts_preserves_order():
    labels = ['zero','old']
    trial = np.array([[.4],[.2]]),np.ones((2,2,1)),np.array(['1','2'])
    axes = ['a','b'],[30]
    packet = dict(genes=np.array(['a','b']),minutes=[30],names=['reg_response'],
                  predictions=np.ones((1,2,1)))
    combined,names = attach(trial,labels,[packet],*axes)
    assert names==labels+['reg_response']
    np.testing.assert_array_equal(combined[0],trial[0])
    np.testing.assert_array_equal(combined[2],trial[2])
    np.testing.assert_array_equal(combined[1][:2],trial[1])
    for key,value in [('genes',['b','a']),('minutes',[90]),('names',['zero']),
                      ('predictions',np.ones((1,2,1))*np.nan)]:
        with pytest.raises(ValueError):
            attach(trial,labels,[{**packet,key:value}],*axes)


def test_manufactured_scope_excludes_older_methods_only_on_matched():
    labels = ['old','new','graph']
    assert scopes('Kiselev',labels,2)=={'matched':['new','graph'],'expanded':labels}
    assert scopes('Manchester',labels,2)==scopes('Kiselev',labels,2)
    assert scopes('Manchester_nt1',labels,2)=={'expanded':labels}
