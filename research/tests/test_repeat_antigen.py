import numpy as np
import pytest
import torch

from scripts.repeat_antigen import MarkerEstimator, training_panels
from scripts.repeat_surface_capture import CaptureEstimator


def example():
    torch.manual_seed(308)
    return torch.randint(0,40,(2,96,27)).float(), torch.randint(0,30,(2,24,20)).float()


def test_zero_correction_exactly_reproduces_supplied_forecaster():
    ref,query = example()
    old = CaptureEstimator('mixture')
    expected = old(ref,query).detach()
    model = MarkerEstimator(old)
    actual = model(ref,query)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.mean().backward()
    assert model.adjust.weight.grad.abs().sum()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_each_specimen_is_independent_and_estimates_are_order_invariant():
    ref,query = example()
    model = MarkerEstimator(CaptureEstimator('mixture')).eval()
    with torch.no_grad():
        model.adjust.weight.normal_(std=.05)
        actual = model(ref,query)
        other = model(ref[:1].flip(1),query[:1,:9].flip(1))
    assert actual.shape==(2,24,7,64)
    assert 0<=actual.min() and actual.max()<=1 and actual.diff(dim=-1).min()>=-1.e-6
    torch.testing.assert_close(actual[:1,:9],other.flip(1),rtol=2.e-5,atol=2.e-6)


def test_constant_reference_is_supported_and_query_labels_rejected():
    ref,query = example()
    model = MarkerEstimator(CaptureEstimator('mixture'))
    assert torch.isfinite(model(ref*0,query*0)).all()
    with pytest.raises(ValueError):
        model(ref,ref)
    with pytest.raises(ValueError):
        model(ref[...,:20],query)


def test_historical_only_training_ignores_newer_files(tmp_path):
    panel = np.ones((256,27))
    np.savez(tmp_path/'development.npz',P1_a=panel)
    np.savez(tmp_path/'historical.npz',**{'FredHutch-a':panel,'Novartis-a':panel})
    for site,n in [('Oxford',108),('Cambridge',42),('Xvir',24),('NIH',17),('MGB',30)]:
        np.savez(tmp_path/f'{site}_full.npz',**{f'{site}-{j}':panel for j in range(n)})
    assert len(training_panels(tmp_path,5))==153
    assert len(training_panels(tmp_path,7))==194
    with pytest.raises(ValueError):
        training_panels(tmp_path,9)
