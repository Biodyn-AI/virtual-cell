import numpy as np
import pytest

from scripts.systems_proteostasis_score import panels, partition, read_new, summarize_panel
from vhcell.systems_field import build_field


def test_partitions_are_disjoint_complete_and_independent_of_control_graph():
    genes = np.array(['A','B','C','D','E'])
    mask = partition(genes,['A','B'],dict(genes=genes,modeled=np.array([1,1,0,0,0],bool),
          pathway_reachable=np.array([0,0,0,0,1],bool),gpr_reachable=np.array([0,0,1,0,1],bool)))
    assert np.flatnonzero(mask['peers']).tolist()==[2,4]
    assert np.flatnonzero(mask['other']).tolist()==[3]
    assert mask['coding'].all()
    np.testing.assert_array_equal(sum(mask[k].astype(int) for k in ('modeled','peers','other')),1)
    with pytest.raises(ValueError):
        partition(genes,['Z'],dict(genes=genes,modeled=mask['modeled']))


def test_expand_prior_models_by_zero_and_use_consistent_gene_mask():
    genes = np.array(['A','B','C','D'])
    trial = (np.array(['D','B','C','Z']),np.array([15]),np.array([[.4],[.5],[.6],[7.]]))
    old = {'old':{'rna':np.array([[1.,2.]])}}
    new = {'new':{'rna':np.array([[3.,4.,5.,6.]])}}
    all_obs = panels(trial,genes,['A','B'],{15:0},np.array(['1','2','X','Y']),
                     old,new,'rna',{'coding':np.ones(4,bool),'peers':np.array([0,0,1,0],bool)})
    y,curves,c = all_obs['coding']
    np.testing.assert_array_equal(y[:,0],[.4,.5,.6])
    np.testing.assert_array_equal(curves[:,:,0],[[0.,2.,0.],[6.,4.,5.]])
    assert list(c)==['Y','2','X']
    assert all_obs['peers'][1].ravel().tolist()==[0.,5.]


def test_best_historical_competitor_uses_only_old_names_and_all_their_pairs():
    y = np.array([[.1,.2],[.4,.5],[.2,.3]])
    forecasts = np.stack([y*0,y*1.6,y*.5,y*.95])
    trials = [(y,forecasts,np.array(['1','2','X']))]
    labels = ['zero','old','625.full','625.no_peers']
    report = summarize_panel(trials,labels,['zero','old'],build_field(labels))
    rows = {r['comparison']:r for r in report['comparisons']}
    assert rows['field']['winner']=='625.no_peers'
    assert rows['historical']['winner']=='50%:zero+old' or rows['historical']['winner']=='25%:zero+old'
    assert rows['historical']['rivals']==5
    np.testing.assert_allclose(rows['historical']['rival_loss'],.2*y.mean())


def test_unissued_new_bank_fails(tmp_path):
    with pytest.raises((ValueError,FileNotFoundError)):
        read_new(tmp_path,'0'*64,{},['X'])
