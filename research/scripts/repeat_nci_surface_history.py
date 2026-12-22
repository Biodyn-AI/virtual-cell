"""Extract all nine wells on the audited calibration plates only."""

import hashlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import repeat_nci_surface_audit as roster
else:
    import repeat_nci_surface_audit as roster


SITES = ("FF", "FG")
RAW = "original/source/ComboDrugGrowth_Nov2017.zip"


def _training_ids(folder):
    release = (folder / "release.sha256").read_bytes()
    if hashlib.sha256(release).hexdigest() != roster.RELEASE:
        raise ValueError("Unexpected NCI release SHA-256")
    manifest = {name: sha for sha, name in
                (line.split("  ", 1) for line in release.decode().splitlines())}
    for name in (RAW, "masked.npy", *(f"held/{site}_inputs.npz" for site in SITES)):
        if roster.file_digest(folder / name) != manifest.get(name):
            raise ValueError(f"Unexpected SHA-256 for {name}")

    masked = np.load(folder / "masked.npy", mmap_mode="r")
    ids = {}
    for site in SITES:
        counts = roster.audit(folder, site)
        grid = pd.read_pickle(folder / f"{site}.pkl")
        # Training includes every grid on a historical plate, not just old roster rows.
        wells = grid.loc[~grid.newplate, roster.WELLS].to_numpy(dtype=np.int64)
        if wells.shape != (counts["training"], 9) or wells.min() < 0 or wells.max() >= len(masked):
            raise ValueError(f"Invalid {site} training well IDs")
        with np.load(folder / "held" / f"{site}_inputs.npz") as archive:
            if not np.array_equal(archive["training_ids"], wells[:, 4]):
                raise ValueError(f"Changed {site} training roster or order")
            if not np.array_equal(archive["y"], masked[wells[:, 4]]):
                raise ValueError(f"Changed {site} historical center responses")
        ids[site] = wells.reshape(-1, 3, 3)
    return ids, masked


def _project(source, ids, masked):
    # Original row numbers are global across both sites. Skip every other record
    # before CSV field conversion, including new plates with repeated line/pair.
    site_code = np.zeros(len(masked), dtype=np.uint8)
    for code, site in enumerate(SITES, start=1):
        site_code[ids[site]] = code
    selected = site_code != 0
    if selected.sum() != sum(wells.size for wells in ids.values()):
        raise ValueError("Overlapping historical IDs")
    rows = pd.read_csv(
        source, usecols=["SCREENER", "VALID", "NSC2", "PERCENTGROWTH"],
        skiprows=lambda line: line > 0 and (line > len(site_code) or site_code[line-1] == 0),
        dtype={"PERCENTGROWTH": np.float64}, float_precision="round_trip",
    )
    if len(rows) != selected.sum() or not rows.VALID.eq("Y").all() or rows.NSC2.isna().any():
        raise ValueError("Historical combination metadata mismatch")
    expected = site_code[selected]
    for code, site in enumerate(SITES, start=1):
        if not np.array_equal(rows.SCREENER.eq(site), expected == code):
            raise ValueError(f"Unexpected row assignment for {site}")
    values = rows.PERCENTGROWTH.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite historical growth")
    growth = np.full(len(masked), np.nan)
    growth[selected] = values
    for site, wells in ids.items():
        centers = wells[:, 1, 1]
        if not np.array_equal(growth[centers], masked[centers]):
            raise ValueError(f"Raw growth disagrees with {site} historical centers")
    return growth


def extract(folder: Path, destination: Path):
    """Write both histories in original training order after verifying both sites."""
    outputs = {site: destination / f"{site}_history.npz" for site in SITES}
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(path)
    ids, masked = _training_ids(folder)
    growth = _project(folder / RAW, ids, masked)
    destination.mkdir(parents=True, exist_ok=True)
    with ExitStack() as rollback:
        for site, path in outputs.items():
            with path.open("xb") as stream:
                rollback.callback(path.unlink, missing_ok=True)
                np.savez_compressed(stream, ids=ids[site], growth=growth[ids[site]])
        rollback.pop_all()
