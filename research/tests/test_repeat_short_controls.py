"""Synthetic 16-reference controls. Keep the tests independent of all study artifacts."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import repeat_short_controls as short
from scripts import repeat_sparse_evaluate as compact
from scripts import repeat_sparse_forest as forest
from scripts import repeat_surface_baselines as base
from scripts import repeat_surface_cytovi as cytovi
from scripts.repeat_antigen import MarkerEstimator
from scripts.repeat_sparse_learning import Sparse
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_network import GRID


def example(n=16):
    rng = np.random.default_rng(16)
    sample = dict(x=rng.poisson(3,(n,7)), y=rng.poisson(5,(n,6)), query=rng.poisson(3,(768,7)))
    sample['y'][:,0] = 0
    sample['y'][:,1] = 5000
    return sample


def test_sixteen_only_and_disjoint():
    sample = example()
    short.validate(sample)
    for bad in (example(17),example(128),dict(sample,x=sample['x']-100),
                dict(sample,y=sample['y'].astype(float)),dict(sample,query=sample['query'][:-1]),
                dict(sample,ids=np.arange(768),reference_ids=np.arange(16))):
        with pytest.raises(ValueError):
            short.validate(bad)


def test_short_traditional_field_with_constant_targets_and_ties(monkeypatch):
    # Exercise the original code with just one tree per fit and a small source bank.
    for attribute in ('ExtraTreesRegressor','RandomForestRegressor'):
        real = getattr(base,attribute)
        def one_tree(*,n_estimators,cls=real,**kwargs):
            return cls(n_estimators=1,**kwargs)
        monkeypatch.setattr(base,attribute,one_tree)
    original = base.historical_subset
    monkeypatch.setattr(base,'historical_subset',lambda h,x,y,q,n:original(h,x,y,q,256))
    sample = example()
    history = base.ranks(np.random.default_rng(15).poisson(2,(256,27)))
    field = short.traditional(history,sample)
    assert tuple(field) == short.TRADITIONAL and len(field)==33
    for key in ('log','rank','clr'):
        np.testing.assert_array_equal(field['neighbors_'+key+'_40'],field['marginal'])
    for key in ('transfer_forest','transfer_neighbors_32','transfer_neighbors_128'):
        assert np.all(field[key][:,0]==1) and np.all(field[key][:,1]==0)
    np.testing.assert_allclose(field['transfer_local_forest'],
                               .5*(field['extra_separate']+field['transfer_forest']),atol=1.e-7)
    del field
    # If all visible profiles coincide, a zero bandwidth has a well-defined limit.
    sample['x'].fill(1)
    sample['query'].fill(1)
    with np.errstate(divide='raise',invalid='raise'):
        for key,cdf in base.local_models(**sample):
            if key=='marginal':
                marginal = cdf
            if key=='kernel_0.5_0.1':
                np.testing.assert_allclose(cdf,marginal,atol=1.e-12)
                break


def test_historical_tree_uses_only_sixteen_order_statistics():
    rng = np.random.default_rng(101)
    panels = {'Oxford-1':rng.poisson(4,(256,27))}
    fitted = forest.fit_panels(panels,trees=2)
    sample = example()
    forecasts = short.historical(fitted,sample)
    assert tuple(forecasts) == short.HISTORICAL
    x,y,w,_,_ = forest.prepare(panels)
    visible = np.vstack((sample['x'],sample['query']))
    all_ranks = base.ranks(visible)
    labels = np.sort(sample['y'],axis=0)[np.floor(16*y).astype(int),np.arange(6)]
    for i in [0,34,767]:
        reference = []
        for tree,_,_ in fitted:
            mask = tree.apply(x)==tree.apply(all_ranks[[16+i]])[0]
            reference.append(np.average(labels[mask,:,None]<=GRID[:-1],axis=0,weights=w[mask]))
        np.testing.assert_allclose(forecasts['history_forest'][i],np.mean(reference,axis=0),atol=1e-7)
    historical = forest.rank_cdf(fitted,visible)
    _,calibrated = forest.transport(historical,np.repeat(sample['y'],8,axis=0))
    np.testing.assert_allclose(calibrated.mean(0),(sample['y'][...,None]<=GRID[:-1]).mean(0),atol=1e-12)
    np.testing.assert_array_equal(forecasts['history_recalibrated'],calibrated[16:].astype('f4'))


def test_compact_uses_only_paired_keys_for_attention():
    torch.manual_seed(7)
    small = Sparse().eval()
    masked = MarkerEstimator(CaptureEstimator('mixture')).eval()
    modules = {mode+'_'+kind:(masked if kind=='masked' else small)
               for mode in ('stable','spectrum') for kind in ('direct','auxiliary','masked')}
    sample = example()
    with pytest.raises(ValueError):
        compact.arrays(sample)
    ref,q = compact.arrays(sample,references=16)
    with pytest.raises(ValueError):
        small(ref,q[:,:1])
    with torch.inference_mode():
        expected = small(ref,q[:,:3],references=16)[0]
        permuted = small(ref.flip(1),q[:,:3],references=16)[0]
    torch.testing.assert_close(expected,permuted,rtol=2e-5,atol=2e-6)
    field = short.compact(modules,sample)
    assert tuple(field)==short.COMPACT and len(field)==10
    np.testing.assert_allclose(field['direct'][:3],expected.numpy()[0],atol=2e-6)
    np.testing.assert_array_equal(field['small_mean'],(field['direct']+field['auxiliary'])/2)


def test_cytovi_query_origin_and_default(monkeypatch):
    sample = example()
    assert cytovi.scaled_panel(**example(128))[0].shape==(896,13)
    with pytest.raises(ValueError):
        cytovi.scaled_panel(**sample)
    values,mask,center,scale = cytovi.scaled_panel(**sample,references=16)
    assert values.shape==mask.shape==(784,13)
    assert mask[:16].all() and mask[:,:7].all() and not mask[16:,7:].any()
    np.testing.assert_allclose(center,np.log1p(sample['y']).mean(0))
    assert np.all(scale>=.25)
    class SyntheticModel:
        @staticmethod
        def setup_anndata(panel,nan_layer):
            np.testing.assert_array_equal(panel.layers[nan_layer],mask)
        def __init__(self,panel,**options):
            self.backbone_markers = panel.var_names[:7]
        def train(self,**options):
            assert options['accelerator']=='cpu'
        def posterior_predictive_sample(self,*,indices,n_samples,protein_list,batch_size):
            np.testing.assert_array_equal(indices,np.arange(16,784))
            return np.zeros((768,6,n_samples),dtype='f4')
    monkeypatch.setattr(cytovi,'runtime',lambda:(SimpleNamespace(settings=SimpleNamespace()),SyntheticModel))
    cdf = cytovi.predict(**sample,references=16)
    cytovi.check_cdf(cdf,6)


def test_assemble_deduplicates_only_the_shared_marginal():
    cdf = np.broadcast_to(np.float32(.5),(768,6,64))
    def field(keys):
        return dict.fromkeys(keys,cdf)
    local,public = field(short.TRADITIONAL),field(short.PUBLIC)
    trees,small,neural = field(short.HISTORICAL),field(short.COMPACT),field(short.LIMITED)
    outputs = short.assemble(local,public,cdf,trees,small,neural)
    assert len(outputs)==72 and tuple(outputs)[:39]==short.CONVENTIONAL
    assert list(outputs)[-1]=='limited'
    neural['marginal'] = np.broadcast_to(np.float32(.4),cdf.shape)
    with pytest.raises(ValueError,match='marginal'):
        short.assemble(local,public,cdf,trees,small,neural)
    with pytest.raises(ValueError):
        short.assemble(local,{},cdf,trees,small,field(short.LIMITED))
