"""Independent scalar checks of the historical-only transfer rules."""
import numpy as np
import pytest
import torch
from scipy.optimize import brentq
from scipy.special import expit

from scripts import systems_redistribution_blind_model as run
from vhcell import systems_redistribution_blind_model as model


def scalar_median(weights,components):
    def residual(x):
        return sum(w*(atom*(x>=0)+(1-atom)*expit((x-mu)/sigma))
                   for w,(atom,mu,sigma) in zip(weights,components,strict=True))-.5
    if residual(-1.e-14)<=0<=residual(0.):
        return 0.
    return brentq(residual,-100.,100.)


def test_logistic_mixture_and_mass_at_zero():
    rng = np.random.default_rng(108)
    weights = rng.dirichlet(np.ones(12),size=200).T
    dist = np.stack((rng.uniform(0,.35,weights.shape),rng.normal(size=weights.shape),
                     rng.uniform(.03,1.,weights.shape)),axis=-1)
    dist[:,0,0] = .8
    for i,mu in [(1,-2.),(2,3.)]:
        dist[:,i,:] = (0.,mu,1.)
    medians = model.median(weights,dist)
    naive = [scalar_median(w,d) for w,d in zip(weights.T,dist.transpose(1,0,2),strict=True)]
    np.testing.assert_allclose(medians,naive,atol=2.e-10,rtol=0.)
    assert medians[0]==0. and (medians==0).sum()>1
    np.testing.assert_allclose(medians[1:3],[-2.,3.],atol=1.e-10)


@pytest.mark.parametrize('bad',['mass','location','scale','weights','negative'])
def test_bad_distributions_refused(bad):
    weights = np.full((2,5),.5)
    dist = np.ones((2,5,3))
    if bad=='weights':
        weights *= .6
    elif bad=='negative':
        weights[:,0] = [-.1,1.1]
    else:
        dist[0,2] = {'mass':(1.1,0.,1.),'location':(.1,np.nan,1.),'scale':(0.,2.,0.)}[bad]
    with pytest.raises(ValueError):
        model.median(weights,dist)


def test_protocol_weights_and_contrast():
    sim = np.ones((6,7))
    w,matched,universal = model.weights(sim,'drug',2)
    for field in [w,matched,universal]:
        np.testing.assert_allclose(field.sum(0),1.)
        np.testing.assert_array_equal(field[::2],field[1::2])
    np.testing.assert_allclose(w,.5*matched+.5*universal)
    assert np.all(matched[:8]==0) and np.all(matched[8:]==.25)
    sim[0] = .25
    altered,state_match,_ = model.weights(sim,'state',2)
    assert np.all(state_match[4:]==0) and np.all(altered[0]<altered[2])
    with pytest.raises(ValueError):
        model.weights(sim,'unregistered',2)
    fit = np.stack([np.broadcast_to([0.,i,1.,i+1.,2.*i],(7,5)) for i in range(12)])
    variants = {mode:fit for mode in model.MODES}
    est = dict(zip(model.METHODS,model.combine(variants,sim,'state',2),strict=True))
    np.testing.assert_allclose(est['transport_matched'],1.5)
    np.testing.assert_allclose(est['transport_all'],5.5)
    np.testing.assert_allclose(est['transport_shrunk'],.5*est['transport_median'])
    np.testing.assert_allclose(est['transport_gap'],(altered*fit[:,:,3]).sum(0))
    np.testing.assert_allclose(est['transport_flat'],(altered*fit[:,:,4]).sum(0))
    np.testing.assert_allclose(est['transport_joint'],.5*(est['transport_gap']+est['transport_median']))


@pytest.mark.parametrize('r',[2,3,4])
@pytest.mark.parametrize('q',[.1,1.])
def test_control_views_and_labels(r,q):
    rng = np.random.default_rng(691)
    raw = rng.integers(0,40,size=(48,2,2,r))
    groups = np.arange(len(raw))%4
    x,y = run.history(raw,groups,q)
    for k in range(r):
        np.testing.assert_array_equal(run.view(raw[:,0,:,k],groups,q),x[:,k])
        for i in range(4):
            keep = groups==i
            scales = np.nanmedian(np.where(raw[~keep]>0,raw[~keep],np.nan),axis=0)
            levels = np.log2(1+raw[keep]/(q*scales))
            mean = np.delete(levels,k,axis=3).mean(-1)
            pre,post = mean[:,0,0]-mean[:,0,1],mean[:,1,0]-mean[:,1,1]
            np.testing.assert_allclose(y[keep,k,0],pre-post,atol=1.e-13)
            np.testing.assert_allclose(y[keep,k,3:],np.column_stack((pre,post)),atol=1.e-13)
        raw2 = raw.copy()
        raw2[:,:,:,k] += 500
        np.testing.assert_array_equal(y[:,k],run.history(raw2,groups,q)[1][:,k])
    with pytest.raises(ValueError):
        run.view(raw[:,0],groups,q)


def test_small_source_training_replay_and_ablations(tmp_path):
    torch.set_num_threads(1)
    rng = np.random.default_rng(818)
    refs = tuple(rng.normal(size=(80,k)).astype('f') for k in (6,7))
    axis = np.arange(60)
    x,y = run.history(rng.integers(0,80,size=(60,2,2,3)),axis%4,.1)
    query = np.arange(5,75)
    pair = x[query%60,1]
    state = model.fit(axis,x,y,refs,seeds=(818,),epochs=2)
    models = tmp_path/'weights.pt'
    torch.save(state,models)
    restored = torch.load(models,map_location='cpu',weights_only=True)
    again = model.fit(axis,x,y,refs,seeds=(818,),epochs=2)
    scores,sim = model.evaluate(state,query,pair,refs)
    assert np.isfinite(sim).all() and (sim[-15:]==.25).all() and (sim<=1.).all()
    assert set(scores)==set(model.MODES)
    for other in (restored,again):
        replay = model.evaluate(other,query,pair,refs)[0]
        for mode,dist in scores.items():
            assert dist.shape==(1,70,5) and np.isfinite(dist).all()
            np.testing.assert_array_equal(dist,replay[mode])
    for j,key in [(0,'no_sequence'),(1,'no_atlas')]:
        changed = list(refs)
        changed[j] = changed[j]*2.
        altered = model.evaluate(state,query,pair,changed)[0]
        for mode in ('assay',key):
            np.testing.assert_array_equal(scores[mode],altered[mode])
        assert not np.array_equal(scores['full'],altered['full'])


@pytest.mark.parametrize('bad',['extra','mismatch','width','digest','fractional','groups'])
def test_read_only_one_verified_pair(tmp_path,bad):
    axis = np.arange(10000)
    labels = axis%21
    fields = dict(common=axis,chromosome=labels,groups=run.split.split_axis(labels),
                  pair=np.zeros((len(axis),2)))
    path = tmp_path/'control.npz'
    np.savez(path,**fields)
    unpacked = run.load_pair(path,run.sha(path),labels)
    for arr,key in zip(unpacked,['common','groups','pair'],strict=True):
        np.testing.assert_array_equal(arr,fields[key])
    if bad=='extra':
        fields['other'] = fields['pair']
    if bad=='mismatch':
        fields['chromosome'] = labels[::-1]
    if bad=='width':
        fields['pair'] = np.zeros((len(axis),4))
    if bad=='fractional':
        fields['pair'][-1,0] = .25
    if bad=='groups':
        fields['groups'][5] = 9
    np.savez(path,**fields)
    with pytest.raises(ValueError):
        run.load_pair(path,'f'*64 if bad=='digest' else run.sha(path),labels)
