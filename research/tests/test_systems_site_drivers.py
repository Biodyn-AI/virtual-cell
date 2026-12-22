import numpy as np
import pytest

from scripts.systems_site_drivers import (layout, schedule, contrasts, compare, blocks, pooling)


def test_native_tokens_and_compartment_conversion():
    names = ('ppERK','ppERKnuc_MKP1','cFos_ppERKnuc','pERK','ppAKT_BAD','pEE1EE1int_G2',
             'pE1HE4','pE1','TSC2_ppAKT','GSK3b_ppAKT','GSK3b')
    volumes = dict.fromkeys(names,2.)
    volumes['ppERKnuc_MKP1'] = 1.
    sensors = pooling(names,volumes)
    assert sensors['ERK'].tolist()==[2,1,2,0,0,0,0,0,0,0,0]
    assert sensors['AKT'].sum()==6
    assert sensors['GSK3B'].sum()==2
    assert sensors['EGFR'].sum()==6
    assert sensors['EGFR'][5]==4.


def test_ratings_use_prestimulus_or_paired_trajectory():
    on = np.array([[1.,2.,4.],[1.,2.,1.]])
    off = np.array([[1.,4.,8.],[1.,.5,.25]])
    a,b,pad = contrasts(on,off)
    adjusted = np.log2(on+pad[:,None])
    np.testing.assert_allclose(a,adjusted-adjusted[:,[0]],atol=1.e-14)
    np.testing.assert_allclose(b,adjusted-np.log2(off+pad[:,None]),atol=1.e-14)
    np.testing.assert_allclose(pad,[8.e-6,2.e-6])
    with pytest.raises(ValueError):
        contrasts(on,off*2)


def test_schedule_inputs_and_reference_times():
    for label in ('Feng','Feng_zero','Gross'):
        minutes = schedule(label)
        assert minutes[0]==0 and (np.diff(minutes)>0).all()
        assert {0,2,4,8,12}<=set(minutes)
        assert minutes[-1]==(2880 if label=='Gross' else 12)
    assert {60,240,480,1440,2880}<=set(schedule('Gross'))
    assert layout('Feng')['E']==3.12 and layout('Feng')['INS']>1700.
    assert sum(layout('Gross').values())==0.
    assert sum(layout('Feng_zero').values())==0.
    with pytest.raises(ValueError):
        schedule('unregistered')


def test_driver_precision_requires_all_observables_and_clocks():
    x = {name:np.zeros((2,3)) for name in ('own','matched','on','off')}
    y = {k:v.copy() for k,v in x.items()}
    y['on'][0,1] = 1.e-6
    check = compare(x,y)
    assert check['on_abs']==1.e-6
    y['matched'][0,1] = .002
    with pytest.raises(ArithmeticError):
        compare(x,y)


def test_sbml_species_cover_full_kinases():
    xml,species,volumes = blocks()
    assert len(species)==1198
    sensors = pooling(species,volumes)
    assert all(v.sum()>0 for v in sensors.values())
    assert np.count_nonzero(sensors['AKT'])==7
    assert np.count_nonzero(sensors['ERK'])==16
    assert len(sensors)==9


def test_output_grid_uses_exact_supplied_initial_condition(monkeypatch):
    from types import SimpleNamespace
    from scripts import systems_site_drivers as model
    initial = np.array([3.e-26,1.])
    def solver(_rhs,span,y,*,t_eval,**kwargs):
        # Dense solver interpolation need not reproduce a tiny time-zero value.
        assert span==(0.,120.) and t_eval.tolist()==[60.,120.]
        return SimpleNamespace(success=True,t=t_eval,y=np.ones((2,2)))
    monkeypatch.setattr(model,'solve_ivp',solver)
    monkeypatch.setattr(model,'BoundedSparseJacobian',lambda _:None)
    output = model.integrate(None,initial,np.array([0.,1.,2.]),1.e-10)
    np.testing.assert_array_equal(output[:,0],initial)
    np.testing.assert_array_equal(output[:,1:],1.)
