"""Synthetic tests of the direct promoter model, independent of any assay."""
import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_ivp

from vhcell.systems_cell import INPUTS
from vhcell.systems_proteostasis import Circuit, simulate as old_solve
from vhcell.systems_promoters import (
    CHANNELS, MODES, Switch, context, configure, simulate, shuffle_indices,
)


def records(n=6):
    genes = np.array([*INPUTS, *[f"GENE{i}" for i in range(4,n)]])
    all_genes = np.ones(n)
    direct = np.arange(n) == 4
    meta = dict(genes=genes, modeled=direct, demand=direct.astype(float),
                pathway_reachable=np.arange(n)==5, gpr_reachable=np.zeros(n,bool),
                delay_min=all_genes*3, rna_half_min=np.full(n,np.nan),
                protein_half_min=all_genes*40, basal=np.ones((n,3)))
    meta["rna_half_min"][0] = 100
    half = 40+np.arange(n,dtype=float)
    half[0] = 100
    reverse = half.copy()
    reverse[1:] = reverse[:0:-1]
    measured = dict(genes=genes, native_min=meta["rna_half_min"],
                    rna_half_min=half, rna_shuffle_min=reverse)
    primary = (np.arange(n)*70)[:,None] * np.ones((n,7))
    chrom = dict(genes=genes, channels=np.array(CHANNELS),
                 promoter_shared=np.zeros(n,bool), available=np.ones((n,7),bool),
                 overlap_bp=primary, upstream_bp=primary[::-1])
    return meta, chrom, measured


def network(mode="full"):
    meta, chrom, measured = records()
    p, kind, switches, _ = configure(meta,chrom,measured,mode)
    signal = np.zeros((6,6))
    t = signal.copy()
    t[4,0] = 1.
    pathway = np.array([0,0,0,0,1,1]).reshape(-1,1)
    gpr = np.zeros((6,0))
    net = Circuit(p,*map(sparse.csr_matrix,(signal,t,pathway,gpr)),kind)
    return net, switches


DRIVER = np.array([[0,2,0],[20,2,0],[21,0,0],[160,0,0]],float)
TIMES = np.array([0,2,5,20,21,30,60,160])


def test_availability_and_attenuated_overlap():
    _, c, _ = records()
    x = c["overlap_bp"]
    x[0,:] = np.nan
    x[1,:] = 0
    x[2:] = 2001
    x[2,1] = np.nan
    c["available"] = np.isfinite(x)
    c["promoter_shared"][3] = True
    g, tau = context(c)
    np.testing.assert_array_equal(g,[.5,.25,.75,.625,.75,.75])
    np.testing.assert_array_equal(tau,[5,5,10,7.5,10,10])
    x[2,1] = 0
    with pytest.raises(ValueError):
        context(c)


def test_switch_equilibria_and_recovery():
    u = Switch(np.array([.25]),np.array([.75]),np.array([10.]))
    equilibrium, rate = u.equilibrium(np.array([5.]))
    np.testing.assert_allclose(equilibrium,2.5)
    np.testing.assert_allclose(rate,.2)
    assert 1 < 1+u.g*(equilibrium-1) < equilibrium < 5
    smaller, _ = u.equilibrium(np.array([.125]))
    assert .125 < smaller < 1
    final, back = u.equilibrium(np.ones(1))
    np.testing.assert_equal(final,1.)
    np.testing.assert_allclose(back,.1)
    with pytest.raises(ArithmeticError):
        u.check(np.array([4.1]))


def test_controls_and_native_clock_preservation():
    m,c,s = records()
    _, _, ref, orig = configure(m,c,s,"full")
    assert ref.f[0] < ref.f[1]
    for name in MODES:
        changed, kind, switch, ix = configure(m,c,s,name)
        expected = s["rna_half_min"]
        if name in ("no_stability","no_both"):
            expected = s["native_min"]
        if name == "shuffle_stability":
            expected = s["rna_shuffle_min"]
        np.testing.assert_equal(changed["rna_half_min"], expected)
        assert kind == (name if name in ("no_peers","no_feedback","no_adaptation","unlimited") else "full")
        if name == "decay_only":
            assert switch is None
            continue
        if name in ("no_chromatin", "no_both"):
            np.testing.assert_equal(switch.g,.5)
            np.testing.assert_equal(switch.tau,5.)
        if name == "constant_active":
            np.testing.assert_equal(switch.f,.25)
        if name == "unsaturated":
            np.testing.assert_equal(switch.f,0.)
        if name == "upstream":
            np.testing.assert_equal(switch.g,ref.g[::-1])
        if name == "instant":
            assert switch.instant
        if name != "shuffle_chromatin":
            np.testing.assert_equal(ix,orig)
    assert len(MODES) == len(set(MODES)) == 15
    s["rna_half_min"][0] += 1
    with pytest.raises(ValueError):
        configure(m,c,s,"full")
    with pytest.raises(ValueError):
        configure(m,c,s,"invented")


def test_joint_shuffle_preserves_evidence_classes():
    m,c,s = records(24)
    indices, strata = shuffle_indices(m,c,s)
    assert strata == 4
    assert (indices != np.arange(24)).any()
    assert indices[0] == 0 and indices[4] == 4 and indices[5] == 5
    np.testing.assert_equal(np.sort(indices),np.arange(24))
    _,_,base,_ = configure(m,c,s,"full")
    _,_,shuffled,ix = configure(m,c,s,"shuffle_chromatin")
    np.testing.assert_equal(indices,ix)
    np.testing.assert_equal(shuffled.f,base.f)
    np.testing.assert_equal(shuffled.tau,base.tau[ix])
    np.testing.assert_equal(shuffled.g,base.g[ix])


def test_legacy_replay_rest_and_drive_removals():
    net, switch = network()
    prior = old_solve(net,TIMES,DRIVER)
    stripped = simulate(net,TIMES,DRIVER,None)
    assert set(stripped) == set(prior)
    for k in prior:
        np.testing.assert_equal(stripped[k], prior[k])
    for name in MODES:
        net, switch = network(name)
        rest = simulate(net,TIMES,DRIVER*[1,0,0],switch)
        for k, v in rest.items():
            np.testing.assert_allclose(v,.25 if k=="free" else 0.,atol=1e-12)
        response = simulate(net,TIMES,DRIVER,switch)
        assert response["rna"][3,4] > 0
        assert (response["rna"][3,5] > 0) == (name != "no_peers")
        if name != "unlimited":
            np.testing.assert_allclose(response["free"] + .75*np.exp2(response["engaged"][:,4]),1.)
    with pytest.raises(ValueError):
        simulate(net,TIMES[::-1],DRIVER,switch)


def test_independent_scalar_integration_and_convergence():
    net, switch = network()
    # Only the direct gene consumes resource in this example. Its transcription
    # factor is an imposed input with a closed-form adaptation response.
    f,g,tau = switch.f[4],switch.g[4],switch.tau[4]
    r = np.log(2)/44
    def rhs(t,state):
        u,p,m,b,v = state
        drive = np.tanh(1.)*(.35+.65*np.exp(-t/60.))
        x = 2**(1.5*np.tanh(drive))
        free = 1.-.75*b/.45
        bind = (.2+r)*.45/.55*free/.25
        return [(x*(1-f*u)-(1-f)*u)/tau,(1-g+g*u-p)/3,
                r*(p-m),bind*(m-b)-(.2+r)*b,np.log(2)/40*(b/.45-v)]
    clocks = TIMES[:4]
    ref = solve_ivp(rhs,(0,20),[1,1,1,.45,1],t_eval=clocks,rtol=1e-11,atol=1e-13)
    assert ref.success
    target = np.log2(ref.y/np.array([1.,1.,1.,.45,1.])[:,None])
    gaps = []
    for step in (1.,.5,.25):
        out = simulate(net,clocks,DRIVER,switch,max_step=step)
        model = np.array([out[k][:,4] for k in ("promoter","precursor","rna","engaged","protein")])
        gaps.append(np.max(np.abs(model-target)))
    assert gaps[0] > 2.5*gaps[1] and gaps[1] > 2.5*gaps[2] and gaps[2]<.0005
