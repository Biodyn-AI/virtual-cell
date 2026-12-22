from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_unavailable_query_uses_only_training_frequency_and_magnitude():
    from competitive_de_rank import model
    donor=np.array([[1.,2.,0.],[-1.,1.,2.],[np.nan,np.nan,np.nan]])
    fc=np.array([[.2,-1.,1.2],[.4,.5,-.3]])
    de=np.array([[True,False,True],[False,False,True]])
    priorities,means=model(donor,[0,1],[2],fc,de,np.array([1.,.2,3.]))
    assert np.allclose(priorities['prior'][0],priorities['neighbors'][0])
    assert np.allclose(priorities['prior'][0],priorities['kernel'][0])
    assert all(np.all(v>=0) for v in means.values())


def test_physical_render_orders_magnitudes_preserves_sign_and_control():
    from competitive_de_rank import render
    prior=np.array([[.7,.2,.9]]);sign=np.array([[-1.,1.,1.]])
    q=np.array([[.15,.4,1.1]]);base=np.log1p([2.,1.,3.])
    mean=render(prior,sign,q,base)
    implied=np.log2(np.expm1(mean)/np.expm1(base))
    assert np.allclose(implied,[[-.4,.15,1.1]],atol=1.e-6)


def test_direct_overlap_averages_equally_ranked_genes():
    from competitive_de_rank_score import direct_overlap
    pred=np.array([[3.,2.,2.,1.],[0.,0.,0.,0.]])
    called=np.array([[True,True,False,False],[False,False,False,False]])
    assert np.allclose(direct_overlap(pred,called),[.75,0.])


def test_joint_physical_rules_cover_zero_control_and_opposing_directions():
    from competitive_de_rank_joint import RULES, physical
    control=np.log1p([2.,3.,0.]);kernel=np.log1p([[4.,12.,0.]])
    centered=np.log1p([[1.,3.,1.]])
    values=physical(control,centered,kernel)
    assert tuple(values)==RULES
    assert np.allclose(values['mix25'],.25*kernel+.75*centered)
    assert all(np.all(np.isfinite(v)) and np.min(v)>=0 for v in values.values())
    assert np.allclose(np.expm1(values['signed25'][0,:2]),np.expm1(.75*np.log1p([1.,12.])+.25*centered[0,:2]))
    assert np.allclose(values['clip'],centered)
    assert np.allclose(values['clip25'][0,2],centered[0,2])


def test_abundance_groups_preserve_zero_and_separate_rare_from_abundant():
    from competitive_de_rank import abundance_bins,model
    controls=np.r_[0.,np.geomspace(.002,3.,20)]
    bins=abundance_bins(controls)
    assert bins[0]==0 and bins[-1]==10 and np.all(np.diff(bins)>=0)
    donors=np.ones((3,len(controls)));sig=np.zeros((2,len(controls)),bool)
    fc=np.stack([np.where(bins<5,3.,.05)]*2)
    _,p=model(donors,[0,1],[2],fc,sig,controls,abundance=True)
    observed=np.log2(np.expm1(p['kernel_abundance'][0,1:])/np.expm1(controls[1:]))
    assert np.allclose(observed,fc[0,1:],atol=1e-5)
