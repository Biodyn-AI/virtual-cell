import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_ivp

from vhcell.systems_cell import INPUTS
from vhcell.systems_proteostasis import Circuit, occupancy, simulate, MODES


DRIVER = np.array([[0.,0.,0.],[1.,3.,1.],[10.,3.,1.],[30.,0.,0.],[300.,0.,0.],[1500.,0.,0.]])
QUERY = np.array([0,5,20,60,150,300,1500])


def circuit(mode='full'):
    genes = np.array([*INPUTS,'X','Y','Z','OTHER','FREE'])
    n = len(genes)
    s = np.zeros((n,n))
    s[4,0] = 3
    t = np.zeros_like(s)
    t[5,4] = 1
    t[4,1] = -1
    path = np.zeros((n,1))
    path[[5,6]] = 1
    reaction = np.zeros_like(path)
    reaction[[4,7]] = 1
    meta = dict(genes=genes,modeled=t.any(1),demand=np.array([0,0,0,0,0,1,1,1,0.]),
                delay_min=np.full(n,3.),rna_half_min=np.full(n,16.),
                protein_half_min=np.full(n,36.),basal=np.ones((n,3)))
    return Circuit(meta,*map(sparse.csr_matrix,(s,t,path,reaction)),mode)


def test_tied_footprints_and_missing_evidence_are_neutral():
    basal = np.array([[1.,1.],[2.,2.],[1.,2.],[0.,3.],[np.nan,1.]])
    np.testing.assert_allclose(occupancy(basal),[.4,.4,.55,.45,.45])


def test_rest_is_stationary_and_negative_stock_is_rejected():
    net = circuit()
    for key,value in simulate(net,QUERY,DRIVER* [1.,0.,0.]).items():
        np.testing.assert_allclose(value,.25 if key=='free' else 0.,atol=1e-12)
    with pytest.raises(ArithmeticError):
        net.check(np.ones(9),np.ones(9)*1.1)
    with pytest.raises(ArithmeticError):
        net.check(np.ones(9),np.ones(9)*.8)


def test_signed_targets_peer_drives_and_controls():
    net = circuit()
    a = np.zeros(len(net.nodes))
    a[net.clamps] = 1.
    a[list(net.nodes).index('X')] = 1.
    z = net.drive(a,np.zeros_like(a))
    assert z[5]>0 and z[4]<0 and z[8]==0.
    np.testing.assert_allclose(z[[6,7]],.3*z[[5,4]])
    for control,indices in [('no_peers',[6,7]),('pathway',[7]),('reaction',[6])]:
        other = circuit(control)
        np.testing.assert_allclose(other.drive(a,np.zeros_like(a))[indices],0.)


def test_engagement_stock_responds_without_transcriptional_change_and_returns():
    prediction = simulate(circuit(),QUERY,DRIVER)
    independent = simulate(circuit('unlimited'),QUERY,DRIVER)
    assert np.min(prediction['free'])<.2499
    assert prediction['free'][-1]==pytest.approx(.25,abs=1e-8)
    np.testing.assert_allclose(prediction['rna'][:,8],0.,atol=1e-12)
    assert abs(prediction['protein'][:,8]).max()>1e-4
    np.testing.assert_allclose(independent['protein'][:,8],0.,atol=1e-12)
    assert np.min(prediction['protein'][:,4])<-.01 and np.max(prediction['protein'][:,5])>.01
    assert prediction['protein'][-1,8]==pytest.approx(0.,abs=1e-6)


def test_direction_free_pool_and_exact_mass_accounting():
    net = circuit()
    pred = simulate(net,QUERY,DRIVER)
    np.testing.assert_allclose(pred['free']+.75*np.exp2(pred['engaged'])@net.w,1.,atol=2e-15)
    changed = simulate(circuit('no_erk'),QUERY,DRIVER)
    assert np.max(abs(changed['rna']))<1e-12
    a = simulate(circuit('no_feedback'),QUERY,DRIVER)
    assert abs(a['activity']-pred['activity']).max()>1e-4
    assert len(set(MODES))==len(MODES)


def test_exponential_midpoint_converges_to_independent_mass_action_ode():
    net = circuit()
    # X receives MAPK1 and is repressed by MAPK3. The four kinase nodes are imposed.
    def rhs(t,state):
        a,h = state[0],state[1:6]
        p,m,b,v = state[6:].reshape(4,9)
        fixed = np.repeat(np.tanh(.5*np.array([np.interp(t,DRIVER[:,0],col) for col in DRIVER[:,1:].T])),2)
        signal = np.r_[fixed,a]
        target = signal-.65*h
        z = np.zeros(9)
        z[4:6] = 1.5*np.tanh([-target[1],target[-1]])
        z[6:8] = .3*z[[5,4]]
        rate = np.log(2)/16
        free = 1-.75*b[5:8].mean()/.45
        binding = (.2+rate)*.45/.55*free/.25
        return np.r_[(np.tanh(.7*fixed[0]+.12*np.log2(v[4]))-a)/5,(signal-h)/60,
                     (2**z-p)/3,rate*(p-m),binding*(m-b)-(.2+rate)*b,np.log(2)/36*(b/.45-v)]
    initial = np.r_[np.zeros(6),np.ones(18),np.full(9,.45),np.ones(9)]
    t = QUERY[:4]
    ref = solve_ivp(rhs,(0,t[-1]),initial,t_eval=t,rtol=1e-10,atol=1e-12,max_step=.2)
    assert ref.success
    ref = np.log2(ref.y[-9:].T)
    gaps = [abs(simulate(net,t,DRIVER,max_step=h)['protein']-ref).max() for h in (1.,.5,.25)]
    assert gaps[0]>2.5*gaps[1] and gaps[1]>2.5*gaps[2] and gaps[2]<.00015
