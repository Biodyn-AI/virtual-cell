import numpy as np
import pytest

from scripts.systems_observation_field import panels, verify_auxiliary, select, roster


def test_predeclared_duplicate_handling_and_sensitivity():
    families = {'600':['linear'],'604':['noise'],'605':['modules'],'608':['path_consensus'],
                '611':['sensor_no_counts','observer'],'612':['anchor']}
    names = sum(families.values(),[])+['601.full','603.full']
    assert select(names,families,'611','main','Kiselev')==[0,1,2,3,4,5,7,8]
    assert select(names,families,'611','active','Kiselev')==[0,1,2,3,5,7,8]
    assert select(names,families,'611','active','Weizmann')==[0,1,2,3,4,5,7,8]
    assert select(names,families,'612','matched','Weizmann')==[6]
    assert select(names,families,'612','main','Weizmann')==[0,1,2,3,6,7,8]
    assert select(names,families,'pool','main','Weizmann')==list(range(9))
    assert select(names,families,'pool','active','Kiselev')==[0,1,2,3,5,6,7,8]


def test_an_auxiliary_cannot_be_a_different_experiment():
    source = {'series':'GSE14987','lab':'Wolfer','egf_ng_ml':50,'minute':120,
              'sha256':'6e4309e277ad4cdc1df4c8854eecf4dbadd98376969f338e31fc249ca9fc1ec3'}
    verify_auxiliary({'auxiliary':source})
    for key,v in [('egf_ng_ml',10),('series','GSE152409'),('minute',1440),('sha256','unknown')]:
        with pytest.raises(ValueError):
            verify_auxiliary({'auxiliary':{**source,key:v}})


def test_pooled_chromosomes_reflect_only_observed_entries_and_panel_splits():
    sets = {'a':(np.array([[np.nan],[.4]]),None,np.array(['B','D'])),
            'b':(np.array([[.2],[1.]]),None,np.array(['C','A']))}
    assert roster(sets,['a','b'])==['A','C','D']
    assert panels('611')==['main','matched','active']
    assert panels('608')==['main','matched']
