import numpy as np
import pytest

from scripts import systems_ribosome_transit_issue as issue


def test_transcript_and_clock_fallbacks():
    n=3
    lengths=np.array([100.,200.,300.])
    ref=dict(valid=np.array([True,False,True]),cds_nt=np.array([240.,np.nan,360.]))
    rna=np.array([100.,200.,np.nan])
    protein=np.array([400.,np.nan,1600.])
    cell=issue.configure(ref,lengths,np.ones(n),rna,protein,np.array([False,True,False]),
                         np.ones(n,bool))
    np.testing.assert_array_equal(cell.length,[80.,200.,120.])
    np.testing.assert_array_equal(cell.rna_half,[100.,200.,240.])
    np.testing.assert_array_equal(cell.protein_half,[400.,1440.,1600.])
    ref['cds_nt'][0]=239.
    with pytest.raises(ValueError):
        issue.configure(ref,lengths,np.ones(n),rna,protein,np.array([False,True,False]),
                        np.ones(n,bool))


def test_grid_refinement_is_locked_before_comparing():
    calls=[]
    def simulator(cell,mean,weight,steps,mode='transit',*,keep=False):
        calls.append((steps,keep))
        return dict(protein=np.array([0.,.0025*(96./steps)**2]))
    fine,precision,steps=issue.refine(None,None,None,guard=lambda:None,solver=simulator)
    assert steps==384 and precision<.001 and calls[-1]==(384,True)
    assert fine['protein'][1]==pytest.approx(.0025/16.)


def test_refuse_grid_failure():
    def simulator(cell,mean,weight,steps,mode='transit',*,keep=False):
        return dict(protein=np.array([steps]))
    with pytest.raises(ArithmeticError):
        issue.refine(None,None,None,guard=lambda:None,solver=simulator)
