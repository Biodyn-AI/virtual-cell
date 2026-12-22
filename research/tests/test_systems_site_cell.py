"""Biological coupling tests with a small synthetic network."""
import numpy as np
from scipy import sparse
import pytest

from vhcell.systems_cell import INPUTS
from vhcell.systems_promoters import Switch
from vhcell.systems_proteostasis import Circuit as Protein
from vhcell.systems_site_kinetics import Circuit as Sites, occupancy
from vhcell.systems_site_cell import integrate, site_step, split, degrees

MINUTES = np.array([0.,2.,12.,60.,180.])
DRIVE = np.array([[0,0,0,0,0],[1,3,3,2,2],[60,1,1,1,1],[180,.5,.5,.5,.5]])


def small(mode='balance'):
    genes = np.array([*INPUTS,'TF','X','Y'])
    n = len(genes)
    s = np.zeros((n,n))
    s[4,0] = -1
    t = np.zeros_like(s)
    t[5,4] = 1.
    t[6,4] = -1.
    m = np.ones(n)
    meta = dict(genes=genes,demand=m,modeled=t.any(1),delay_min=3*m,rna_half_min=10*m,
                protein_half_min=25*m,basal=np.ones((n,3)))
    empty = sparse.csr_matrix((n,0))
    net = Protein(meta,sparse.csr_matrix(s),sparse.csr_matrix(t),empty,empty)
    mask = np.array([True])
    records = dict(nodes=net.nodes,substrate_node=np.array([4]),site_activity=np.ones(1),
                   site_conflict=~mask,site=np.array([0]),enzyme_node=np.array([0]),
                   operation=np.array([1]),self_edge=~mask)
    complex_links = sparse.csr_matrix(([1.,1.],([5,6],[6,5])),shape=(n,n))
    sites = Sites(records,{'kinase_compatible':mask},net.signal,net.clamps,mode)
    return net,Switch(.25*m,.5*m,5*m),sites,np.array([4]),complex_links


def test_new_stock_dilutes_occupancy_toward_baseline():
    d = np.array([.25,-.1])
    constant = np.ones(2)
    np.testing.assert_allclose(site_step(d,constant,constant,.3,1.),d*np.exp(-.8))
    np.testing.assert_allclose(site_step(d,2*constant,constant,0.,.5),
                               occupancy(d,2*constant,constant,.5,2.,.5))


def test_formation_split_conserves_synthesis_and_respects_partners():
    graph = small()[-1]
    ids = np.array([5,6])
    stock = np.r_[np.ones(5),1.5,.5]
    retained,short = split(stock,graph[ids],ids)
    np.testing.assert_allclose(short,[.5,0.])
    np.testing.assert_allclose(retained[ids]+short,stock[ids])
    np.testing.assert_array_equal(retained[:5],1.)


def test_rest_is_stationary_and_state_count_excludes_redundant_observables():
    model = small()
    assert degrees(*model)==5*7+2*5+1+2-4
    empty = DRIVE.copy()
    empty[:,1:] = 0.
    result = integrate(*model,empty,MINUTES)
    for k,v in result.items():
        np.testing.assert_allclose(v,.25 if k=='free' else 0.,atol=2.e-14)


def test_modification_changes_rna_and_the_partner_pool():
    model = small()
    new = integrate(*model,DRIVE,MINUTES)
    old = integrate(*small('no_feedback'),DRIVE,MINUTES)
    at_hour = list(MINUTES).index(60.)
    assert new['rna'][at_hour,5]>0>old['rna'][at_hour,5]
    # The activation decays faster than its adaptive arm. By 180 minutes
    # their signed difference and the RNA response have both reversed.
    assert 0<new['activity'][-1,4]<.65*new['adaptation'][-1,4]
    assert old['rna'][-1,5]<new['rna'][-1,5]<0
    assert np.max(new['provisional'][:,0])>0.
    np.testing.assert_allclose(new['site_abundance'][:,0],new['site'][:,0]+new['protein'][:,4])
    np.testing.assert_allclose(.75*np.exp2(new['engaged'])@model[0].w+new['free'],1.)


def test_convergence_and_removals():
    model = small()
    new = integrate(*model,DRIVE,MINUTES)
    finer = integrate(*model,DRIVE,MINUTES,subdivide=2)
    no_dilution = integrate(*model,DRIVE,MINUTES,mode='no_dilution')
    sole = integrate(*model,DRIVE,MINUTES,mode='no_assembly')
    assert all(abs(new[k]-finer[k]).max()<.002 for k in new)
    assert abs(new['site']-no_dilution['site']).max()>1.e-5
    assert np.max(sole['provisional'])==0.
    assert sole['protein'][-1,5]>new['protein'][-1,5]
    with pytest.raises(ValueError):
        integrate(*model,DRIVE,MINUTES,mode='unknown')
