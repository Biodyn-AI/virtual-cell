import numpy as np
import pytest
from repeat_erk_tabdpt_promote import promote_file


def save(path, values, names=("mean", "median")):
    np.savez(
        path,
        ids=np.array(["a", "b"]),
        train_ids=np.array(["c", "d"]),
        names=np.array(names),
        values=np.array(values),
    )


def test_no_clobber_preserves_an_already_issued_cpu_part(tmp_path):
    a = tmp_path / "stage.npz"
    b = tmp_path / "canonical.npz"
    save(a, [[1.0, 2.0], [3.0, 4.0]])
    save(b, [[1.000001, 2.0], [3.0, 4.0]])
    original = b.read_bytes()
    receipt = promote_file(a, b)
    assert b.read_bytes() == original and receipt["first_writer"] == "existing"
    assert 0 < receipt["max_abs_difference"] < 0.0001


def test_missing_part_is_immutable_and_mismatched_cpu_agreement_is_refused(tmp_path):
    a = tmp_path / "stage.npz"
    b = tmp_path / "canonical.npz"
    save(a, [[1.0, 2.0], [3.0, 4.0]])
    assert promote_file(a, b)["first_writer"] == "native_cuda"
    same = b.read_bytes()
    save(a, [[1.2, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="tolerance"):
        promote_file(a, b)
    assert b.read_bytes() == same


def test_cached_issue_requires_original_full_and_partial_seed_distributions(tmp_path):
    import json

    from repeat_erk_tabdpt_promote import cached_validation

    assert cached_validation(tmp_path, {}) == {}
    for block, mode, rows in [(0, "direct", 256), (15, "residual", 160)]:
        path = (
            tmp_path
            / "2026-12-07-repeat-tabdpt-gpu/native_bridge/context_cache/validation"
            / f"chunk_{block:02d}"
        )
        path.mkdir(parents=True)
        from repeat_erk_tabdpt_resident import sha

        (path / "raw_parity.json").write_text(json.dumps({"passed_raw_limits": True}))
        record = {
            "mode": mode,
            "rows": rows,
            "all_eight_contexts_identical": True,
            "passed_all_limits": True,
            "raw_receipt": sha(path / "raw_parity.json"),
        }
        (path / "final_distribution_agreement.json").write_text(json.dumps(record))
    evidence = cached_validation(tmp_path, {"group_00_07.json": 8})
    assert evidence["cached_groups"] == {"group_00_07.json": 8}
    assert sorted(evidence["original_reference_receipts"]) == ["direct", "residual"]
    (path / "raw_parity.json").write_text("{}")
    with pytest.raises(ValueError, match="original"):
        cached_validation(tmp_path, {"group_00_07.json": 8})
