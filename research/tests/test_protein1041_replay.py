import numpy as np
import torch
from scripts import protein1041_replay as audit


def test_recover_all_network_controls():
    torch.manual_seed(19)
    z = torch.randn(4,139,25)
    y = torch.randint(0,4,(4,128,6)).float()
    models = {k:audit.issue.net.Network(k).eval() for k in audit.issue.net.MODES}
    ends = np.cumsum([11,9,10,11])
    expected = audit.issue.direct(models,z,y,ends)
    actual = audit.recover(models,z.numpy(),y.numpy(),ends)
    np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-6)


def test_refit_variants():
    rng = np.random.default_rng(99)
    records = []
    terms = []
    for s in range(4):
        a,b = rng.normal(size=(2,s+8,6))
        p = rng.normal(size=(7,s+8,6))
        errors = rng.normal(size=(s+8,6))
        x = audit.issue.features(a,b,p)
        records.append([(a,b,p,errors)])
        terms.append(audit.issue.moments(x,errors))
    w = audit.issue.solve(np.stack(terms))
    independent = audit.refit(records)
    np.testing.assert_allclose(independent,w,rtol=0.,atol=1.e-12)
    prediction = a+np.einsum('md,mnkd->mnk',w,x)
    np.testing.assert_allclose(audit.correction(a,b,p,independent),prediction,rtol=0.,atol=1.e-12)
