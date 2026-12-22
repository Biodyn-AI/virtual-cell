import numpy as np
import pytest
import torch

from scripts import repeat_pattern_predict as portable


def sample():
    rng = np.random.default_rng(128)
    return dict(x=rng.integers(1, 21, size=(128, 7)), y=rng.integers(60, size=(128, 6)),
                query=rng.integers(1, 21, size=(768, 7)), ids=np.arange(768),
                reference_ids=np.arange(768, 896), inputs=np.array(portable.INPUTS),
                markers=np.array(portable.TARGETS))


def test_only_exact_schema_and_distinct_identifiers(tmp_path):
    path = tmp_path / 'case.npz'
    fields = sample()
    np.savez(path, **fields)
    portable.read(path)
    for change in (dict(ids=fields['ids']*0), dict(reference_ids=fields['ids'][:128]),
                   dict(inputs=fields['inputs'][::-1]), dict(markers=fields['markers'][::-1]),
                   dict(query=fields['query'].astype(float)), dict(x=fields['x']*0), dict(outcomes=fields['y'])):
        np.savez(path, **{**fields, **change})
        with pytest.raises(ValueError):
            portable.read(path)


def test_pattern_order_marginalization_and_no_overwrite(tmp_path):
    torch.manual_seed(34)
    fields = sample()
    state = ([portable.issue.model.Pattern().eval()], [portable.issue.model.channel.network().eval()])
    source, dest = tmp_path / 'test.npz', tmp_path / 'prediction.npz'
    np.savez(source, **fields)
    portable.predict(state, source, dest)
    with np.load(dest) as saved:
        assert saved['probability'].shape == (768, 64)
        np.testing.assert_array_equal(saved['ids'], fields['ids'])
        np.testing.assert_array_equal(saved['bits'] @ (1 << np.arange(6)), np.arange(64))
        np.testing.assert_allclose(saved['probability'].sum(1), 1.)
        np.testing.assert_allclose(saved['above'], saved['probability'] @ saved['bits'])
        np.testing.assert_array_equal(saved['cut'], portable.issue.target.thresholds(fields['y']))
        np.testing.assert_array_equal(saved['most_likely'], saved['probability'].argmax(1))
    with pytest.raises(FileExistsError):
        portable.predict(state, source, dest)


def test_weight_hash_must_match_before_loading(tmp_path):
    for name in portable.WEIGHTS:
        (tmp_path / name).write_bytes(b'changed')
    with pytest.raises(ValueError):
        portable.load(tmp_path)
