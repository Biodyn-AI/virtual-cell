"""Coupling, positivity, mass and clock checks for study 726."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from test_systems_site_cell import small, MINUTES, DRIVE
from vhcell.systems_translation_cell import (
    MODES, Transit, degrees, integrate, total_protein, movement,
)


def fixture():
    net,switch,sites,targets,links = small()
    n = len(net.genes)
    return (net,switch,sites,targets,links,np.linspace(95,570,n),np.linspace(1.,10.,n))


def test_coordinates_and_unforced():
    model = fixture()
    n = len(model[0].genes)
    expected = 13*n+2+2*model[2].n+1-4
    assert degrees(*model)==expected
    z,diagnostic = integrate(*model,DRIVE,MINUTES,mode='zero')
    assert z['translation'].shape==(len(MINUTES),n,8)
    assert diagnostic['mass']<1.e-12
    summary = movement(z,model[2].forced,1.e-12)
    assert summary['changed']==0 and summary['coordinates']==expected
    for response in z.values():
        np.testing.assert_allclose(response,0.,atol=2.e-13)


def test_late_feedback_and_clock_resolution():
    model = fixture()
    a,qa = integrate(*model,DRIVE,MINUTES)
    b,qb = integrate(*model,DRIVE,MINUTES,subdivide=2)
    assert qa['mass']<1.e-12 and qb['mass']<1.e-12
    assert qa['minimum']>0. and 0.<qa['free_min']<=1.<=qa['free_max']
    assert np.max(abs(a['rna']))>.001 and np.max(abs(a['protein']))>.0001
    assert np.max(abs(a['protein']-b['protein']))<.001
    assert np.max(abs(a['translation'][:,5,0]-a['translation'][:,5,7]))>1.e-5
    assert np.max(a['provisional'])>0.
    for mode,key in [('no_abundance','activity'),('no_dilution','site'),
                     ('no_assembly','protein'),('no_competition','protein'),
                     ('no_crowding','protein'),('instant','protein')]:
        control,_ = integrate(*model,DRIVE,MINUTES,mode)
        assert np.max(abs(a[key]-control[key]))>1.e-10
    assert len(set(MODES))==len(MODES)


def test_frozen_driver_and_assembly_against_ode():
    length,loading = np.array([450.]),np.array([3.])
    k,b = .03,np.log(2.)/120.
    transport = Transit(length,loading,np.array([k]),np.array([0]),'no_competition')
    original = np.array([[.4,.15,.13,.1,.07,.05,.01,.03,.20,-.15]])
    stranded,short = .12,.35
    dt = 2.4
    x,p = transport.advance(original,np.array([short]),np.array([1.37]),np.array([stranded]),dt)
    forcing = 1.37/(1.+.37*10.*loading[0]/length[0])
    def derivative(_,state):
        dy = (k+b)*(state[7]-state[8])
        do = k*(state[8]-stranded-state[9])
        dl = k*stranded-(k+b)*state[10]
        # Verify total mass under diversion and accelerated provisional removal.
        total = (k*state[8]+b*(state[9]+state[10]))/(k+b)
        assert (k*dy+b*(do+dl))/(k+b)==pytest.approx(
            k*(state[7]-total)-b*b/(k+b)*state[10],abs=1.e-14)
        return np.r_[2400./length[0]*(np.r_[forcing,state[:7]]-state[:8]),dy,do,dl]
    solution = solve_ivp(derivative,(0,dt),np.r_[1.+original[0],short],
                         method='DOP853',rtol=1.e-12,atol=1.e-14)
    np.testing.assert_allclose(np.r_[1.+x[0],p],solution.y[:,-1],atol=5.e-12,rtol=0.)
    observed = total_protein(x,p,np.array([0]),np.array([k/(k+b)]))
    np.testing.assert_allclose(observed,1.+(k*x[:,8]+b*(x[:,9]+p))/(k+b))


def test_instantaneous_translation_limit():
    clock = np.array([.02,.04])
    ids = np.array([],int)
    engine = Transit(np.array([300.,600.]),np.array([2.,3.]),clock,ids,'instant')
    empty = np.zeros(0)
    x,_ = engine.advance(np.zeros((2,10)),empty,np.array([.4,1.3]),empty,1.)
    np.testing.assert_allclose(np.ptp(x[:,:8],axis=1),0.,atol=1.e-14)
    assert engine.mass<1.e-14


def test_invalid_inputs():
    model = fixture()
    with pytest.raises(ValueError):
        integrate(*model,DRIVE[1:],MINUTES)
    with pytest.raises(ValueError):
        integrate(*model,DRIVE,MINUTES,mode='unregistered')
    with pytest.raises(ValueError):
        integrate(*model[:-1],-model[-1],DRIVE,MINUTES)
