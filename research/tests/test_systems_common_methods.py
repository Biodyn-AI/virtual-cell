import numpy as np
import pandas as pd
import pytest
from scripts import systems_common_methods as m


def test_unshared_winners_still_set_the_denominator():
    table = pd.DataFrame({'a':[1.,2.,1.4,1.3],'b':[np.nan,20.,10.,11.]},
                         index=['local','old','middle','stable'])
    r = m.audit(table,'old')
    assert r['counts']==[4,3] and r['common']==3
    assert r['leaders']==['local','middle'] and r['choice']=='stable'
    assert r['excess']['local']==[0.,None]
    np.testing.assert_allclose(r['excess']['stable'],[30.,10.])
    assert not r['winners'] and not any(r['within'].values())


def test_alphabetical_tie_break_and_joint_tolerance():
    sites = pd.DataFrame({'a':[1.,1.,1.003,1.017],'b':[1.,1.,1.001,1.004]},
                         index=['b','a','new','old'])
    sample = m.audit(sites,'old')
    assert sample['winners']==2 and sample['choice']=='a'
    assert sample['within']=={'0.1':2,'0.5':3,'1':3,'2':4}
    assert sample==m.audit(sites.iloc[::-1],'old')


def test_collisions_infinite_or_nonpositive_errors_and_missing_nominee_fail():
    sites = pd.DataFrame({'a':[1.,1.],'b':[2.,3.]},index=['a','b'])
    for bad in (sites.rename(index={'b':'a'}),sites*0.,sites*np.inf,sites.drop('a')):
        with pytest.raises(ValueError):
            m.audit(bad,'a')
