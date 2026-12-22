import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_local_masks_exclude_any_late_information_on_held_proteins():
    from repeat_turnover_local_peptide_fit import validate_inputs

    z = {
        "ids": np.array(["A", "B"]),
        "anchor": np.array([1, 0], bool),
        "parent": np.array([0, 1]),
        "has_assay": np.array([1, 0], bool),
        "matched_late": np.array([0.3, np.nan]),
        "late": np.array([[0.3], [np.nan]]),
    }
    p = {
        "ids": z["ids"].copy(),
        "anchor": z["anchor"].copy(),
        "y": np.array([0.3, np.nan]),
    }
    validate_inputs(z, p)
    z["matched_late"][1] = 0.9
    with pytest.raises(ValueError, match="held"):
        validate_inputs(z, p)


def test_deployable_global_nomination_equals_the_selected_fixed_rule_exactly():
    from repeat_turnover_local_peptide_fit import native
    from repeat_turnover_recovery_weights import gene_folds

    rng = np.random.default_rng(59)
    ids = np.array([f"G{i:03}" for i in range(120)])
    tr = gene_folds(ids, "test/", 3) != 0
    gene = np.repeat(np.arange(len(ids)), 5)
    gx = rng.uniform(size=(len(ids), 8))
    x = rng.uniform(size=(len(gene), 9))
    y = np.where(tr, gx[:, 0], np.nan)
    late = np.where(tr[gene] & (np.arange(len(gene)) % 4 != 0), x[:, 0], np.nan)
    z = {
        "ids": ids,
        "anchor": tr,
        "y": y,
        "X": x,
        "parent": gene,
        "series": np.arange(len(gene)) % 3,
        "has_assay": tr[gene],
        "matched_late": late,
        "focus": gx[:, :4],
        "archive_x": gx,
        "gene_X": gx,
    }
    out = native(z)
    w = out["global_weight"][0]
    names = out["names"].tolist()
    assert np.array_equal(out["ids"], ids[~tr])
    assert np.array_equal(
        out["values"][:, names.index("global_grid")],
        out["values"][:, names.index(f"fixed/detection_{w}/peptide_0.5")],
    )


def test_local_fallback_executes_the_same_streamed_numerical_program_as_linux():
    from repeat_turnover_local_peptide_fit import remote

    found = remote(
        (), 'out={"offset":z["x"]+.25}', {"x": np.array([0.1, 0.3])}, "local"
    )
    np.testing.assert_array_equal(found["offset"], np.array([0.1, 0.3]) + 0.25)
