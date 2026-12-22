import hashlib

import numpy as np
import pytest
import torch

from scripts.repeat_percentile_learning import Network
from scripts.repeat_screen_predict import INPUTS, TARGETS, load, predict, run


def test_matches_bin_sums_and_tie_allocation():
    models = [Network('ordinal').eval() for _ in range(2)]
    x = np.random.default_rng(42).poisson(10, (83, 6))
    with torch.inference_mode():
        estimates = [m(torch.tensor(x, dtype=torch.float32)[None])[1][0].softmax(-1)
                     for m in models]
        expected = torch.stack([p[..., 12:].sum(-1) for p in estimates]).double().mean(0)
    scores, weights = predict(models, x)
    np.testing.assert_array_equal(scores, expected.numpy())
    np.testing.assert_allclose(weights.sum(0), 8.3)
    _, tied = predict(models, np.ones((21, 6), int))
    np.testing.assert_allclose(tied, .1)
    with pytest.raises(ValueError):
        predict(models, np.zeros((31, 6), int))
    with pytest.raises(ValueError):
        predict(models, x.astype(float))


def test_file_round_trip_and_weight_integrity(tmp_path):
    path = tmp_path/'weights.pt'
    states = [Network('ordinal').state_dict() for _ in range(2)]
    torch.save(states, path)
    path.with_suffix('.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    source = tmp_path/'example.npz'
    target = tmp_path/'output.npz'
    x = np.ones((83, 6), int)
    ids = np.arange(83)
    for markers, keys in [(INPUTS[::-1], ids), (INPUTS, ids*0)]:
        np.savez(source, counts=x, markers=markers, ids=keys)
        with pytest.raises(ValueError):
            run(tmp_path, source, target)
    np.savez(source, counts=x, markers=INPUTS, ids=ids)
    run(tmp_path, source, target)
    with np.load(target) as f:
        assert f['markers'].tolist() == list(TARGETS)
        np.testing.assert_array_equal(f['ids'], ids)
        assert f['tail_scores'].shape == x.shape
        np.testing.assert_allclose(f['review_weights'].sum(0), 8.3)
    with pytest.raises(FileExistsError):
        run(tmp_path, source, target)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='SHA-256'):
        load(tmp_path)
