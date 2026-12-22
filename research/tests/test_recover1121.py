import numpy as np
import pytest

from scripts.recover1121 import query, reconstruct


def test_mask_rejects_non_numeric_infinite_unknown_and_small():
    genes = [str(i) for i in range(512)]
    complete = {g: 0. for g in genes[:256]}
    x = query(complete, genes)
    assert np.isnan(x[:, 256:]).all()
    assert x.shape == (1, 512)
    np.testing.assert_equal(query(dict(complete, **{'0': np.float64(0.)}), genes), x)
    for invalid in [dict(complete, nope=0), {'1': 0.}, dict(complete, **{'0': np.inf}),
                    dict(complete, **{'0': False}), dict(complete, **{'0': '0.5'})]:
        with pytest.raises(ValueError):
            query(invalid, genes)


def test_refuse_unverified_checkpoint(tmp_path):
    root = tmp_path
    (root / 'dev').mkdir()
    (root / 'dev/covariances.npz').write_bytes(b'unverified')
    with pytest.raises(ValueError, match='Unexpected file'):
        reconstruct(root, {})
