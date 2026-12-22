import hashlib
import json

import numpy as np
import pytest
from repeat_tabdpt_group import pack_contexts
from repeat_tabdpt_group_worker import reduced_blocks


def make_frozen_chunks(root, alter=False):
    rng = np.random.default_rng(42)
    contexts = {
        f"case_{n:02d}": rng.normal(size=(1, 4, 128)).astype("f4") for n in range(8)
    }
    labels = rng.normal(size=(1, 4)).astype("f4")
    shas = []
    expected = []
    for index, n in enumerate((3, 2)):
        arrays = {}
        predictions = []
        for ordinal, (key, ctx) in enumerate(contexts.items()):
            q = rng.normal(size=(1, n, 128)).astype("f4")
            x = np.concatenate((ctx, q), axis=1)
            if alter and index and ordinal == 1:
                x[0, 0, 0] += 1
            arrays[key + "_x"] = x
            arrays[key + "_y"] = labels
            predictions.append(q[0, :, :2] + labels.mean())
        expected.append(sum(predictions) / np.float32(8))
        path = root / f"chunk_{index:02d}.npz"
        np.savez_compressed(path, **arrays)
        shas.append(hashlib.sha256(path.read_bytes()).hexdigest())
    (root / "capture.json").write_text(json.dumps({"issues": shas, "chunks": 2}))
    return expected


def test_reduced_blocks_preserve_original_seed_order_and_rows(tmp_path):
    expected = make_frozen_chunks(tmp_path)
    packed = tmp_path / "whole.npz"
    pack_contexts(tmp_path, packed)

    def fake(xs, ys):
        return (xs[0, ys.shape[1] :, :2] + ys.mean())[:, None, :]

    with np.load(packed) as source:
        actual = list(reduced_blocks(source, fake, start_regression=0))
    for ix, (rows, predictions) in enumerate(actual):
        assert rows == ix
        assert np.array_equal(expected[ix], predictions)


def test_different_observed_context_prevents_grouping(tmp_path):
    make_frozen_chunks(tmp_path, alter=True)
    with pytest.raises(ValueError, match="context"):
        pack_contexts(tmp_path, tmp_path / "whole.npz")
