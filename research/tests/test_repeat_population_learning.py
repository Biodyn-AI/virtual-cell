import numpy as np
import pytest
import torch

from scripts.repeat_population_learning import panel_weights, simulate, stratified, estimate


def test_equal_lab_weight_and_greater_coverage_of_larger_specimens():
    panels = {k:np.ones((n,27)) for k,n in [
        ('P1_a',900), ('Oxford-a',900), ('Oxford-b',3600), ('Cambridge-a',900),
        ('FredHutch-a',900), ('Novartis-a',900)]}
    keys,weight = panel_weights(panels)
    by_name = dict(zip(keys,weight))
    assert by_name['Oxford-a'] + by_name['Oxford-b'] == pytest.approx(.2)
    assert by_name['Oxford-b'] == pytest.approx(2*by_name['Oxford-a'])
    assert by_name['P1_a'] == pytest.approx(.2)
    panels['Newcastle-x'] = np.ones((1000,27))
    with pytest.raises(ValueError):
        panel_weights(panels)


def test_sampling_without_duplicate_cells_or_out_of_range_indices():
    sizes=torch.tensor([400,896])
    weights=torch.tensor([0.,1.])
    table=torch.arange(1296)[:,None].expand(-1,27).float()
    packets=stratified(table,sizes,weights,8)
    assert packets.shape == (8,256,27)
    assert all(len(torch.unique(row[:,0])) == 256 for row in packets)
    assert packets.min() >= 400 and packets.max() < 1296
    for mode in ('spectrum','stable'):
        transformed = simulate(packets,mode)
        assert transformed.shape == packets.shape and transformed.min()>=0
        assert transformed.isfinite().all() and torch.equal(transformed,transformed.round())


def test_averaging_distributions_is_equivariant_and_free_of_order_assumptions():
    class Mean:
        def __call__(self,ref,x):
            return ref[...,0].mean(1,keepdim=True).unsqueeze(2)+x[:,:,:1]
    ref = torch.randn(1,128,27)
    query = torch.randn(1,768,20)
    prediction = estimate(Mean(),ref,query)
    torch.testing.assert_close(prediction,Mean()(ref,query))
    torch.testing.assert_close(prediction,estimate(Mean(),ref.flip(1),query.flip(1)).flip(1))
