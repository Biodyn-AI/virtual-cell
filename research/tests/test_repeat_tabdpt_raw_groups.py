import json

import numpy as np
import pytest
from repeat_tabdpt_group import digest
from repeat_tabdpt_raw_groups import join_inputs, split_outputs


def build(root):
    paths = []
    for j, rows in enumerate([3, 2]):
        path = root / f"chunk_{j:02d}.npz"
        contents = {}
        for seed in range(8):
            prefix = f"case_{seed:02d}"
            x = np.full((1, 7 + rows, 128), seed, dtype=np.float32)
            x[:, 7:] = j
            contents[prefix + "_x"] = x
            contents[prefix + "_y"] = np.full((1, 7), seed, dtype=np.float32)
        np.savez_compressed(path, **contents)
        paths.append(path)
    (root / "capture.json").write_text(
        json.dumps({"chunks": 2, "sizes": [3, 2], "issues": [digest(p) for p in paths]})
    )


def test_restores_every_original_seed_and_tail_without_reordering(tmp_path):
    build(tmp_path)
    packed = tmp_path / "joined.npz"
    capture = join_inputs(tmp_path, packed)
    with np.load(packed) as p:
        assert len(p.files) == 32
        assert p["block_01_case_07_x"].shape == (1, 9, 128)
    raw = tmp_path / "combined.npz"
    values = {
        f"block_{j:02d}_case_{i:02d}": np.full((rows, 1, 2064), 10 * j + i, np.float32)
        for j, rows in enumerate([3, 2])
        for i in range(8)
    }
    np.savez_compressed(raw, **values)
    split_outputs(
        tmp_path,
        tmp_path / "issued",
        capture,
        raw,
        {"output_sha256": digest(raw)},
        False,
    )
    with np.load(tmp_path / "issued/gpu_logits_01.npz") as final:
        assert len(final.files) == 8
        np.testing.assert_array_equal(final["case_07"], values["block_01_case_07"])
    proof = json.loads((tmp_path / "issued/gpu_logits_01.json").read_text())
    assert proof["input_sha256"] == digest(tmp_path / "chunk_01.npz")
    values.pop("block_00_case_01")
    np.savez_compressed(raw, **values)
    with pytest.raises(ValueError, match="ensemble"):
        split_outputs(
            tmp_path,
            tmp_path / "invalid",
            capture,
            raw,
            {"output_sha256": digest(raw)},
            False,
        )


def test_rejects_changed_signed_packet(tmp_path):
    build(tmp_path)
    (tmp_path / "chunk_01.npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA"):
        join_inputs(tmp_path, tmp_path / "joined.npz")
