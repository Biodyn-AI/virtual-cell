import hashlib

import numpy as np
import pandas as pd
import pytest

from scripts import repeat_nci_surface_audit as audit
from scripts import repeat_nci_surface_history as history


def snapshot(folder, monkeypatch, flaw=None):
    """Interleave unseen plates with training plates and reverse dose order."""
    for sub in ("held", "original", "original/source", "original/analog"):
        (folder / sub).mkdir()
    metadata, raw, expected, masked = [], [], {}, []
    for site in ("FF", "FG"):
        grids, historical = [], []
        for i in range(3):
            held = i == 1
            key = dict(site=site, experiment="e", plate=str(i), line=f"L{i}",
                       first="11", second="22")
            ids = np.arange(len(raw), len(raw)+9)[::-1].reshape(3, 3)
            for rank in reversed(range(9)):
                a, b = divmod(rank, 3)
                record = len(raw)
                metadata.append(dict(key, a=2.**a, b=2.**b, record=record, valid="Y",
                                     date="day", lot1="x", lot2="x", au="M", bu="M"))
                value = record - 10.25
                masked.append(value if rank == 4 and not held else np.nan)
                raw.append([site, "Y", "22", "NEVER READ" if held else value])
            wells = dict(zip([f"r{j}" for j in range(8)], np.delete(ids, 4)))
            grids.append(dict(key, **wells, center=ids[1, 1], a=.5, b=.5, pair="11/22",
                              new=held, newplate=held, newpair=False, date="day"))
            if not held:
                historical.append(ids)
            for agent in ("11", "22"):
                for level in range(3):
                    metadata.append(dict(site=site, experiment="e", plate="mono", line=f"L{i}",
                                         first=agent, a=2.**level, au="M", lot1="x", date="day",
                                         record=len(raw), valid="Y"))
                    raw.append([site, "Y", None, "IGNORE"])
                    masked.append(np.nan)
        grid = pd.DataFrame(grids)
        if site == "FG" and flaw == "geometry":
            grid.loc[0, "r0"] = grid.loc[1, "r0"]
        grid.to_pickle(folder / f"{site}.pkl")
        for directory, index in [("original", 0), ("original/analog", 2), ("held", 1)]:
            grid.iloc[[index]].to_csv(folder / directory / f"{site}_roster.csv.gz", index=False)
        expected[site] = np.array(historical)
        centers = expected[site][:, 1, 1].copy()
        y = centers - 10.25
        if site == "FG":
            if flaw == "training":
                centers[0] = grids[1]["center"]
            if flaw == "masked":
                masked[centers[0]] += 1
            if flaw == "y":
                y[0] += 1
            if flaw == "raw center":
                raw[centers[0]][3] += 1
            if flaw == "missing":
                raw[historical[1][0, 0]][3] = np.nan
            if flaw == "site":
                raw[historical[1][2, 1]][0] = "FF"
        np.savez(folder / "held" / f"{site}_inputs.npz", y=y, training_ids=centers)
        monkeypatch.setitem(audit.EXPECTED, site, (2, 0, 1))
    pd.DataFrame(metadata).set_index("record", drop=False).to_pickle(folder / "meta.pkl")
    np.save(folder / "masked.npy", masked)
    source = folder / "original/source/ComboDrugGrowth_Nov2017.zip"
    pd.DataFrame(raw, columns=["SCREENER", "VALID", "NSC2", "PERCENTGROWTH"]).to_csv(
        source, index=False
    )
    manifest = "".join(f"{audit.file_digest(p)}  {p.relative_to(folder)}\n"
                       for p in folder.rglob("*") if p.is_file())
    (folder / "release.sha256").write_text(manifest)
    monkeypatch.setattr(audit, "SOURCE", audit.file_digest(source))
    monkeypatch.setattr(audit, "RELEASE", hashlib.sha256(manifest.encode()).hexdigest())
    return expected


def test_training_only_and_original_two_axis_order(tmp_path, monkeypatch):
    expected = snapshot(tmp_path, monkeypatch)
    out = tmp_path / "out"
    history.extract(tmp_path, out)
    for site, ids in expected.items():
        with np.load(out / f"{site}_history.npz") as archive:
            assert set(archive.files) == {"ids", "growth"}
            assert archive["ids"].dtype == np.int64 and archive["growth"].dtype == np.float64
            np.testing.assert_array_equal(archive["ids"], ids)
            np.testing.assert_array_equal(archive["growth"], ids - 10.25)


@pytest.mark.parametrize("flaw", ["geometry", "training", "masked", "y", "raw center",
                                  "missing", "site"])
def test_inconsistent_archive_aborts_both_sites(tmp_path, monkeypatch, flaw):
    snapshot(tmp_path, monkeypatch, flaw)
    with pytest.raises(ValueError):
        history.extract(tmp_path, tmp_path / "out")
    assert not list((tmp_path / "out").glob("*"))


@pytest.mark.parametrize("name", ["release.sha256", "masked.npy", "held/FG_inputs.npz",
                                  "original/source/ComboDrugGrowth_Nov2017.zip"])
def test_input_hashes_fail_closed(tmp_path, monkeypatch, name):
    snapshot(tmp_path, monkeypatch)
    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        history.extract(tmp_path, tmp_path / "out")


def test_existing_second_output_is_preserved(tmp_path, monkeypatch):
    snapshot(tmp_path, monkeypatch)
    existing = tmp_path / "FG_history.npz"
    existing.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        history.extract(tmp_path, tmp_path)
    assert existing.read_bytes() == b"previous" and not (tmp_path / "FF_history.npz").exists()


def test_write_failure_rolls_back_both(tmp_path, monkeypatch):
    snapshot(tmp_path, monkeypatch)
    save = np.savez_compressed

    def fail_second(stream, **arrays):
        save(stream, **arrays)
        if (tmp_path / "FG_history.npz").exists():
            raise OSError("full")

    monkeypatch.setattr(np, "savez_compressed", fail_second)
    with pytest.raises(OSError, match="full"):
        history.extract(tmp_path, tmp_path)
    assert not list(tmp_path.glob("*_history.npz"))
