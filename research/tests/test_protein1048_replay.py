import numpy as np
import torch

from scripts import protein1048_replay as review
from scripts import protein1048_issue as issue


def test_independent_double_precision_recovers_padding_ties_and_reordering():
    torch.manual_seed(55)
    net = issue.net.Recover().eval()
    rng = np.random.default_rng(16)
    ref = rng.integers(0,7,(5,128,11))
    ref[0,:,1] = 0
    q = [rng.integers(0,7,(k,5)) for k in (36,40,47,45,38)]
    q[0][:,1] = 0
    r = torch.as_tensor(ref,dtype=torch.float32)
    z,lengths = issue.visible(r,q)
    expected = issue.predict(net,z,r,lengths)
    actual = review.recover({k:v.numpy() for k,v in net.state_dict().items()},ref,q)
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-6)


def test_precision_audit_requires_identical_saved_predictions_even_on_irregular_queries():
    torch.manual_seed(31)
    net = issue.net.Recover().eval()
    rng = np.random.default_rng(16)
    ref = rng.integers(0,200,(3,128,11))
    q = [rng.integers(0,6,(k,5)) for k in (21,33,79)]
    r = torch.as_tensor(ref,dtype=torch.float32)
    z,lengths = issue.visible(r,q)
    saved = issue.predict(net,z,r,lengths)
    errors = review.precision(net,ref,q,saved)
    assert errors['double_gap']<1.e-10 and errors['single_rms']<1.e-6
    assert next(net.parameters()).dtype==torch.float32
    saved[1,2] += 1.e-10
    with np.testing.assert_raises(AssertionError):
        review.precision(net,ref,q,saved)
