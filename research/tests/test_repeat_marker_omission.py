"""Only reference outcomes can select which input a forecast discounts."""
import numpy as np
import pytest

from scripts import repeat_marker_omission as model


def test_uninformative_or_noisy_removal_keeps_the_full_panel():
    full = np.full((128,6,64),.5)
    errors = np.where(np.arange(128)[:,None,None]%2,.5,-.5)*np.ones_like(full)
    reduced = np.broadcast_to(full,(7,*full.shape)).copy()
    reduced[0] += .2
    weights = model.select(full,errors,reduced)
    np.testing.assert_array_equal(weights,np.zeros((7,6)))


def test_selects_one_marker_per_target_and_preserves_a_convex_combination():
    full = np.zeros((128,6,64))
    errors = np.ones_like(full)
    reduced = np.zeros((7,*full.shape))
    reduced[0,:,1] = 1.
    reduced[1,:,2] = .25
    weights = model.select(full,errors,reduced)
    np.testing.assert_allclose([weights[0,1],weights[1,2],weights.sum()],[1,1,2])
    errors[:] = .4
    weights = model.select(full,errors,reduced)
    assert weights[0,1]==pytest.approx(.4)
    output = model.combine(full,reduced,weights)
    np.testing.assert_allclose(output[:,1],.4)
    np.testing.assert_allclose(output[:,2],.25)
    with pytest.raises(ValueError):
        model.combine(full,reduced,weights+1.)


def test_held_prediction_uses_no_withheld_reference_target():
    import torch

    class Predictor:
        def __call__(self,ref,q):
            # A fold-specific fingerprint would leak if the omitted 16 labels entered its own input.
            observed = ref[:,:,20].mean(1)
            return observed[:,None,None,None].expand(len(q),q.shape[1],7,64)
    ref = torch.zeros(1,128,13)
    ref[:,:16,7] = 1
    from scripts.repeat_sparse_calibration import crossfit
    forecast,_ = crossfit([Predictor()],ref)
    np.testing.assert_array_equal(forecast[:16],0)
    assert np.all(forecast[16:]>0)


def test_mask_is_global_in_input_channel_only():
    import torch
    ref = torch.ones(1,128,13)
    query = torch.ones(1,768,7)
    a,b = model.mask(ref,query,3)
    assert not a[:,:,3].any() and not b[:,:,3].any()
    assert a.sum()==128*12 and b.sum()==768*6
    assert ref.min()==query.min()==1
    with pytest.raises(ValueError):
        model.mask(ref,query,7)


def test_omission_correction_keeps_valid_probabilities_and_changes_only_selected_columns():
    full = np.ones((3,6,64))*.6
    corrected = np.tile(np.linspace(0,1,64),(3,6,1))
    changed = full.copy()
    changed[:,2,:16] = .15
    changed[:,2,48:] = .85
    actual = model.update(corrected,full,changed)
    np.testing.assert_allclose(actual[:,[0,1,3,4,5]],corrected[:,[0,1,3,4,5]])
    assert np.diff(actual,axis=-1).min()>=0 and actual.min()>=0 and actual.max()<=1
    assert np.any(actual[:,2]!=corrected[:,2])


def test_hindsight_cannot_choose_a_new_control_or_a_corrected_forecast():
    # The eighth option is the last uncorrected omission, the ninth the local selection.
    losses = np.full((3,11,6),.5)
    losses[:,1] = .25
    losses[:,-2:] = .1
    report = model.summarize(dict(losses=losses,best_loss=[.4]*3))
    assert report['contrasts']['hindsight_vs_student']['gain']==0
    assert report['contrasts']['hindsight_vs_prior_winner']['loss']==pytest.approx(.5)
    assert report['contrasts']['updated_vs_sparse']['gain']==pytest.approx(.15)
