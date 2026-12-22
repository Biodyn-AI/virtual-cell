import numpy as np
import pytest
import torch

from scripts import protein1041_issue as issue


def test_common_and_marker_normalization():
    rng = np.random.default_rng(42)
    grams,examples = [],[]
    for s in range(4):
        n = s+6
        a,b = rng.normal(size=(2,n,6))
        direct = rng.normal(size=(7,n,6))
        errors = rng.normal(size=(n,6))
        x = issue.features(a,b,direct)
        assert x.shape==(7,n,6,14)
        np.testing.assert_allclose(x.mean(1),0.,atol=1.e-14)
        for k in range(6):
            np.testing.assert_allclose(x[:,:,k,2+2*k:4+2*k],x[:,:,k,:2])
        grams.append(issue.moments(x,errors))
        examples.append((x,errors))
    w = issue.solve(np.stack(grams))
    for model in range(7):
        designs,labels = [],[]
        for x,e in examples:
            scale = 2*np.linalg.norm(e)
            designs.append(x[model].reshape(-1,14)/scale)
            labels.append(-e.ravel()/scale)
        dense = np.vstack([*designs,np.sqrt(.002)*np.eye(14)])
        target = np.concatenate([*labels,np.zeros(14)])
        np.testing.assert_allclose(w[model],np.linalg.lstsq(dense,target,rcond=None)[0],atol=1.e-12)
    with pytest.raises(ValueError):
        issue.solve(np.stack(grams[:3]))


def test_panel_order_no_padding_effect():
    torch.manual_seed(2)
    nets = {k:issue.net.Network(k) for k in issue.net.MODES}
    z = torch.randn(4,137,25)
    y = torch.randint(0,5,(4,128,6)).float()
    ends = np.cumsum([6,8,7,9])
    p = issue.direct(nets,z,y,ends)
    assert p.shape==(7,30,6)
    for block in np.split(p,ends[:-1],axis=1):
        np.testing.assert_allclose(block.mean(1),.5,atol=2.e-12,rtol=0.)
    z[0,134:] = 2.
    np.testing.assert_allclose(p,issue.direct(nets,z,y,ends),atol=2.e-6,rtol=0.)
    assert np.max(abs(p[0]-p[4]))>1.e-5
