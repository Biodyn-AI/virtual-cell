"""Tests for 724 coverage, fixed controls and the scale of averaging."""
import numpy as np
from vhcell.systems_ribosome_transit import Cell,simulate
from scripts import systems_response_clock_issue as issue


def example():
    site = np.array([960.,np.nan,420.,550.,1100.,np.nan])
    native = np.array([960.,np.nan,np.nan,550.,1100.,np.nan])
    valid = np.array([True,False,True,True,True,True])
    complex_status = np.array([False,True,True,False,True,True])
    external = np.tile([300.,500.,np.nan,900.],(6,1))
    clocks = issue.infer(native,external,site,complex_status)
    cell = Cell(length=np.arange(100.,700.,100.),loading=np.arange(1.,7.),
                rna_half=np.full(6,120.),protein_half=np.nan_to_num(site,nan=1440.),
                complex=complex_status,valid=valid)
    return cell,clocks,np.array([.5,0.,-.5,.8,.25,-.3])


def test_shift_and_missing():
    cell,c,_ = example()
    present = cell.protein_half!=1440.
    assert np.median(c['shifted'][present])==1440.
    np.testing.assert_array_equal(c['median'][present],np.median(cell.protein_half[present]))
    for key in ('original','shifted','median','day','original_shuffle','shifted_shuffle'):
        np.testing.assert_equal(c[key][~present],1440.)
    for key in ('original','shifted'):
        np.testing.assert_equal(np.sort(c[key+'_shuffle']),np.sort(c[key]))


def test_reproduction_and_two_windows():
    cell,c,x = example()
    bank,supplies = issue.project(cell,c,x,.7,24,wait=lambda:None)
    assert list(bank)==list(issue.LABELS)
    assert len(set(bank))==21
    for label,mode in [('original_24','transit'),('original_12','recent'),
                       ('day_24','constant_protein')]:
        earlier = simulate(cell,x,.7,24,mode)
        np.testing.assert_allclose(bank[label],earlier['protein'],rtol=0.,atol=5.e-13)
        np.testing.assert_allclose(supplies[label[-2:]],earlier['supply'],rtol=0.,atol=5.e-13)
    for response in bank.values():
        np.testing.assert_equal(response[~cell.valid],0.)
    fine = issue.refined(cell,c,x,.7,24,wait=lambda:None)
    np.testing.assert_allclose(fine,bank['marginal'],rtol=0.,atol=5.e-13)
    assert np.max(abs(fine-(bank['marginal_24']+bank['marginal_12'])/2))>1.e-6


def test_all_null_at_rest():
    cell,c,x = example()
    bank,_ = issue.project(cell,c,0*x,.7,24,wait=lambda:None)
    for prediction in bank.values():
        np.testing.assert_allclose(prediction,0.,atol=1.e-13)
