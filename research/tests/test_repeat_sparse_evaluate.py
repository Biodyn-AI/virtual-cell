"""Exercise the sparse diagnostic on generated counts, including unavailable columns."""
import numpy as np
import pytest
import torch

from scripts.repeat_sparse_distill import padded
from scripts.repeat_sparse_evaluate import arrays, historical, library, summarize
from scripts.repeat_sparse_learning import PREDICT, SEEN, EXTRA


def paired():
    rng = np.random.default_rng(42)
    return dict(x=rng.poisson(12,(128,20)),y=rng.poisson(2,(128,7)),
                query=rng.poisson(3,(768,20)))


def test_reference_alignment_and_zero_padding():
    full = paired()
    sample = historical(full)
    first,query = arrays(sample)
    reference,masked = padded(first,query)
    torch.testing.assert_close(reference[:,:,SEEN+PREDICT],first)
    torch.testing.assert_close(masked[:,:,SEEN],query)
    assert not reference[:,:,EXTRA].count_nonzero()
    assert not masked[:,:,[j for j in EXTRA if j<20]].count_nonzero()
    full['y'][:,6] = 1000000
    full['x'][:,1] = 200
    full['query'][:,1] = 300
    for new,old in zip(arrays(historical(full)),(first,query)):
        torch.testing.assert_close(new,old)


def test_inputs_are_counts_on_the_common_panel():
    with pytest.raises(ValueError):
        arrays(paired())
    sample = historical(paired())
    sample['y'] = sample['y'].astype(float)
    sample['y'][0,0] = .5
    with pytest.raises(ValueError):
        arrays(sample)


def test_diagnostic_reports_paired_supervision_and_loss_against_best():
    surface = {m+'_'+k:np.full((2,),v) for m in ['stable','spectrum']
               for k,v in [('direct',3.),('auxiliary',2.),('masked',5.)]}
    field = library(surface)
    np.testing.assert_array_equal(field['small_mean'],[2.5,2.5])
    summary = summarize({k:np.tile(v,3) for k,v in field.items()})
    assert summary['ablation']['auxiliary']['percent']==pytest.approx(100/3)
    assert summary['ablation']['auxiliary']['interval97_5']==pytest.approx([1.,1.])
    assert summary['previous']['auxiliary']['percent']==pytest.approx(60.)
    assert set(summary['scores'])==set(field)
