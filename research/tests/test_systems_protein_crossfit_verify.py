"""Cross-check study 973 reviewer implementations on synthetic rows."""
import numpy as np
import torch

from scripts import systems_protein_crossfit as m
from scripts import systems_protein_crossfit_verify as v


def test_reviewer_coefficients_and_errors():
    torch.manual_seed(166)
    gen = np.random.default_rng(42)
    rows = [gen.poisson(1.5,size=(128+n,5)).astype('f') for n in (71,83,82,63)]
    y = gen.integers(0,5,size=(4,128,6))
    z = torch.nn.utils.rnn.pad_sequence([m.twin.features(torch.from_numpy(x)[None])[0] for x in rows],
                                        batch_first=True)
    models = [m.twin.Twins() for _ in range(3)]
    weights = [{k:t.double().numpy() for k,t in n.state_dict().items()} for n in models]
    forecast = m.hidden(z[:,:128],torch.tensor(y).float(),models)
    x = [v.old.features(a) for a in rows]
    rebuilt = v.masked(x,y,weights)
    np.testing.assert_allclose(forecast,rebuilt,rtol=0.,atol=2e-6)
    held = np.stack([forecast]*3)
    direct = gen.random((3,sum(len(a)-128 for a in rows),6))
    ends = np.cumsum([len(a)-128 for a in rows])
    extra = m.corrections(z,y,held,direct,ends)
    replayed = v.recover(x,y,held,direct,ends)
    np.testing.assert_allclose(extra,replayed,rtol=0.,atol=2e-7)


def test_verification_of_design_and_ablation_order():
    rng = np.random.default_rng(3)
    bank = rng.random((285,58,6))
    direct = rng.random((3,58,6))
    extra = rng.normal(size=(5,2,58,6))
    np.testing.assert_allclose(v.design(bank,direct,extra),m.design(bank,direct,extra),atol=2e-13)
    for (mode,ids,n),(key,indices,width) in zip(m.selections(),v.selections(),strict=True):
        assert mode==key and width==n
        np.testing.assert_array_equal(ids,indices)
