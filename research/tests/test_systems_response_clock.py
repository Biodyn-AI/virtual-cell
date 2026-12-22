"""Analytic transfer through ribosomes and two protein ages against dense dynamics."""
from dataclasses import replace
import numpy as np
from scipy.linalg import expm

from vhcell.systems_ribosome_transit import Cell, simulate
from vhcell.systems_response_clock import (
    step, standardize, clock_nodes, matched_order, drive, readout, assay, posterior,
)


def toy():
    return Cell(length=np.array([45.,320.,600.,3000.,9750.]),
                loading=np.array([1.,1.,40.,1.,5.]),
                rna_half=np.array([15.,60.,20.,150.,410.]),
                protein_half=np.array([100.,240.,680.,12.,800.]),
                complex=np.array([True,False,True,True,False]),
                valid=np.array([True,True,False,True,True]))


def test_cumulative_against_expm():
    v = np.array([4.,1.,.04,.04,.04,.04])
    r = np.array([.01,.5,.04,.4,.03999999999,.04000000001])
    clock = np.array([0.,.1,10.,60.,120.,1000.])
    actual = step(v,r,clock)
    for i,(speed,rate) in enumerate(zip(v,r,strict=True)):
        matrix = np.diag(-np.r_[[speed]*8,rate])+np.diag(np.r_[[speed]*7,rate],k=-1)
        expected = [1-expm(t*matrix)[8].sum() for t in clock]
        np.testing.assert_allclose(actual[i],expected,atol=2.e-8,rtol=0.)


def test_step_identity_at_coincident_rate():
    from scipy.special import gammainc
    clock = np.linspace(0,200,101)
    actual = step(np.array([.1]),np.array([.1]),clock)
    np.testing.assert_allclose(actual[0],gammainc(9,.1*clock),atol=2.e-14)


def test_full_budget_and_protein_readout():
    cell = toy()
    mean = np.array([.2,-.25,0.,.85,-.95])
    for mode,duration,crowding in [('transit',1440,True),('recent',720,True),
                                   ('no_crowding',1440,False)]:
        ref = simulate(cell,mean,.65,48,mode)
        inlet,free = drive(cell,mean,duration,48,crowding)
        np.testing.assert_allclose(free,ref['supply'],atol=2.e-13,rtol=0.)
        fold = readout(cell,inlet,cell.protein_half)
        np.testing.assert_allclose(assay(fold,cell.valid,.65),ref['protein'],rtol=0.,atol=4.e-13)


def test_uncertain_rates_before_observation():
    cell = toy()
    mean = np.array([.2,-.25,0.,.85,-.95])
    inlet,_ = drive(cell,mean,1440,48,True)
    location,sd = np.log2(cell.protein_half),np.full(5,.25)
    expected = []
    for z in (0.,-np.sqrt(3.),np.sqrt(3.)):
        alt = replace(cell,protein_half=np.exp2(location+sd*z))
        final = simulate(alt,mean,.4,48,keep=True)['states'][-1]
        share = 120/(120+alt.protein_half)
        expected.append(share*final[:,8]+(1-share)*final[:,9])
    average = np.average(expected,axis=0,weights=[4,1,1])
    np.testing.assert_allclose(posterior(cell,inlet,location,sd),average,atol=5.e-13,rtol=0.)


def test_clock_names_and_no_dundee():
    raw = np.array([300.,600.,np.nan,1200.,900.])
    cols = np.array([[100.,390.,200.,2000.],[500.,440.,300.,10.],
                     [np.nan,np.nan,np.nan,4.],[600.,120.,250.,600.],[320.,250.,120.,60.]])
    eligible = np.isfinite(raw)
    loc,sd = clock_nodes(raw,cols,eligible)
    np.testing.assert_allclose(np.median(loc[eligible]),np.log2(1440.))
    assert loc[2]==np.log2(1440.) and sd[2]==0.
    expected = 1/np.sqrt(1/.6**2+1/.65**2+3/.9**2)
    np.testing.assert_allclose(sd[eligible],expected)
    cols[:,3] = 1.e-5
    np.testing.assert_array_equal(clock_nodes(raw,cols,eligible),(loc,sd))
    np.testing.assert_allclose(np.nanmedian(standardize(raw)),0.,atol=2.e-15)


def test_strata_and_reproducibility():
    rng = np.random.default_rng(907)
    native,complexes,covered = rng.random((3,200))>.5
    covered |= native
    order = matched_order(native,complexes,covered)
    np.testing.assert_equal(np.sort(order),np.arange(len(covered)))
    np.testing.assert_equal(order,matched_order(native,complexes,covered))
    np.testing.assert_equal(order[~covered],np.flatnonzero(~covered))
    for group in (native,complexes,covered):
        np.testing.assert_equal(group[order],group)
    assert (order!=np.arange(len(order))).sum()>70
