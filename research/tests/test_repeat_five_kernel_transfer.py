import numpy as np
import pytest
import torch

from scripts import repeat_five_gating as gate
from scripts import repeat_five_kernel_transfer as transfer
from scripts import repeat_five_tangent as dense
from scripts.repeat_five_prototypes import Prototypes


@pytest.mark.parametrize('ties', [False, True])
def test_streamed_conditional_counts_match_original_all_six_versions(ties):
    rng = np.random.default_rng(108)
    x = rng.integers(1 if ties else 8, size=(3, 25, 5))
    features = rng.normal(size=(3, 25, 64)) * (not ties)
    y = rng.integers(9, size=(3, 16, 6))
    original, _ = dense.predict(x, features, y)
    values, check = transfer.distributions(list(x), list(features), y, batch=7)
    assert check < 1.e-9
    np.testing.assert_allclose(np.stack(values), original, rtol=0, atol=1.e-11)


def test_different_query_lengths_preserve_identity_and_permutation():
    rng = np.random.default_rng(605)
    x = [rng.integers(5, size=(n, 5)) for n in (33, 36, 51)]
    features = [rng.normal(size=(len(t), 64)) for t in x]
    y = rng.integers(7, size=(3, 32, 6))
    curves, _ = transfer.distributions(x, features, y, batch=32)
    reverse, _ = transfer.distributions(x[::-1], features[::-1], y[::-1], batch=11)
    assert [a.shape for a in curves] == [(6, k, 6, 64) for k in (1, 4, 19)]
    for a, b in zip(curves, reverse[::-1], strict=True):
        np.testing.assert_allclose(a, b, atol=1.e-11, rtol=0)
    with pytest.raises(ValueError):
        transfer.distributions(x, features[::-1], y)
    with pytest.raises(ValueError):
        transfer.distributions(x, features, -y)


def test_128_cell_features_match_two_original_encoders():
    torch.manual_seed(7)
    x = torch.randint(25, (2, 134, 5)).double()
    y = torch.randint(22, (2, 128, 6)).double()
    nets = [Prototypes().double().eval() for _ in range(2)]
    with torch.no_grad():
        encoded = torch.cat([4*torch.cat(m.initial(x, y)[:2], 2) for m in nets], 2)
    expected, _ = dense.predict(x.numpy(), encoded.numpy(), y.numpy())
    panels = list(x[:, 128:].numpy())
    got, gap = transfer.forecast(nets, x[:, :128].numpy(), y.numpy(), panels)
    np.testing.assert_allclose(np.stack(got), expected, atol=1.e-10, rtol=0)
    assert gap < 1.e-9
    with pytest.raises(ValueError):
        transfer.forecast(nets[:1], x[:, :128].numpy(), y.numpy(), panels)


def test_refit_requires_unchanged_start_and_one_replacement_only():
    rng = np.random.default_rng(45)
    def cdf(k):
        return rng.dirichlet(np.ones(65), size=(2, k, 128, 6)).cumsum(-1)[..., :64]
    base = cdf(4)
    reference = base.copy()
    labels = rng.integers(15, size=(2, 128, 6))
    kernels = cdf(6)
    fitted, _ = gate.fit(base, labels)
    expected = {'joint_'+k: v.copy() for k, v in fitted.items()}
    coefs, err = transfer.calibrate(base, labels, kernels, expected)
    assert err < 1.e-9
    np.testing.assert_array_equal(base, reference)
    values = transfer.combine(kernels[0], base[0, [0, 2, 3]], coefs)
    assert len(values) == len(transfer.METHODS) == 9
    np.testing.assert_array_equal(values[0], kernels[0, 0])
    for j, mode in enumerate(dense.MODES):
        sample = reference.copy()
        sample[:, 1] = kernels[:, j]
        control = gate.issue(sample[0], gate.fit(sample, labels)[0])
        idx = transfer.METHODS.index('kernel_transfer_'+mode)
        np.testing.assert_array_equal(values[idx], control[-1])
        if j == 0:
            np.testing.assert_array_equal(values[1:3], control[4:6])
    expected['joint_scale'] *= .9
    with pytest.raises(ValueError):
        transfer.calibrate(base, labels, kernels, expected)
