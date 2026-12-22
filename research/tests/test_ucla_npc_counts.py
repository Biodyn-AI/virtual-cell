import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ucla_npc_counts import observe, summarize_cells
from ucla_npc_pack import complete_archive, tar_bytes


def test_full_library_normalization_precedes_averaging_and_empty_cells_drop():
    # The third gene is outside the example downstream readout but contributes
    # to the per-cell library size. The third cell has no counts.
    batch = io.BytesIO()
    np.savez(batch, i=[0, 2, 0, 1], p=[0, 2, 4, 4], x=[1, 3, 6, 2], depth=[4, 8, 0])
    batch.seek(0)
    with np.load(batch, allow_pickle=False) as cells:
        mean, count = summarize_cells(cells, 3)
    fractions = np.array([[1/4, 0, 3/4], [6/8, 2/8, 0]])
    np.testing.assert_allclose(mean, np.log1p(53912 * fractions).mean(axis=0))
    assert count == 2


@pytest.mark.parametrize("bad", [
    {"depth": [8]}, {"x": [1.5, 2]}, {"i": [1, 1]}, {"p": [0, 1]}, {"i": [-1, 0]},
])
def test_rejects_inconsistent_or_noninteger_raw_counts(bad):
    with pytest.raises(ValueError):
        summarize_cells(dict(i=[0, 1], p=[0, 2], x=[1, 2], depth=[3]) | bad, 2)


def test_held_output_pairs_each_treatment_with_its_own_well(tmp_path):
    cohorts = io.BytesIO()
    with tarfile.open(fileobj=cohorts, mode="w") as archive:
        def add(name, content):
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))

        groups, targets = ["REP1", "REP2"], ["TCF7L2", "TP53"]
        add("manifest.json", json.dumps(dict(groups=groups, targets=targets,
            genes=["X", "Y"], excluded_targets=targets)).encode())
        for group, ctrl in zip(groups, [1, 3]):
            for label, x in zip(["control", *targets], [ctrl, 2, 4]):
                part = io.BytesIO()
                np.savez_compressed(part, i=[0, 1], p=[0, 2], x=[x, 1], depth=[x + 1],
                                    cell_ids=[f"{label}_I_{group}_M5_Reg"])
                add(f"{group}/{label}.npz", part.getvalue())
    cohorts.seek(0)
    observe(cohorts, tmp_path / "observed.npz")
    with np.load(tmp_path / "observed.npz", allow_pickle=False) as saved:
        for group, ctrl in enumerate([1, 3]):
            for target, x in enumerate([2, 4]):
                expected = np.log1p(53912 * np.array([x, 1]) / (x + 1))
                expected -= np.log1p(53912 * np.array([ctrl, 1]) / (ctrl + 1))
                np.testing.assert_allclose(saved["observed"][group, target], expected)
        assert saved["n_treated"].tolist() == [[1, 1], [1, 1]]


def test_incomplete_raw_archive_is_never_published(tmp_path):
    destination = tmp_path / "cohorts.tar"
    with pytest.raises(RuntimeError):
        with complete_archive(destination) as archive:
            tar_bytes(archive, "manifest.json", b"{}")
            assert not destination.exists()
            raise RuntimeError("simulated interrupted extraction")
    assert not destination.exists()
