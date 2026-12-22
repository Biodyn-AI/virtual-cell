import numpy as np
import pytest
from repeat_turnover_gpu_original import prefix_bank
from repeat_turnover_16h_runpod import compare_kumo


def test_first_batch_preserves_every_quantile_and_all_training_rows():
    quantiles=np.arange(3996,dtype=np.float32).reshape(4,999)/4000
    full=dict(quantiles=quantiles,values=np.column_stack([quantiles[:,499],quantiles.mean(1)]),
              ids=np.array(['a','b','c','d']),train_ids=np.array(['j','k','l']),names=np.array(['median','mean']))
    subset=prefix_bank(full,2)
    assert subset['ids'].tolist()==['a','b'] and subset['train_ids'].tolist()==['j','k','l']
    assert compare_kumo(subset,subset)['quantiles']==1998
    with pytest.raises(ValueError):prefix_bank(full,5)
