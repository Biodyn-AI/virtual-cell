"""Replay NCI grid enrollment using only the pinned metadata and three rosters."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .repeat_matrix_data import KEY, NEIGHBORS, file_digest, matrices
else:
    from repeat_matrix_data import KEY, NEIGHBORS, file_digest, matrices


RELEASE = "d822bf046dd23f38dab36555aa65953a2c0623eb7924599caad127145584b72b"
SOURCE = "69367a8b654908ebf70a752548c8d240fda2b751336eff0241a5986628696100"
# Complete archive, repeated line/pair on new plate, receiving grids.
EXPECTED = {"FF": (139218, 120, 11187), "FG": (144300, 1306, 3960)}
PLATE = ["experiment", "plate"]
WELLS = [*NEIGHBORS[:4], "center", *NEIGHBORS[4:]]


def _verified_inputs(folder, site):
    release = (folder / "release.sha256").read_bytes()
    if hashlib.sha256(release).hexdigest() != RELEASE:
        raise ValueError("Unexpected NCI release SHA-256")
    manifest = {name: sha for sha, name in
                (line.split("  ", 1) for line in release.decode().splitlines())}
    # The raw ZIP digest is a declaration in the pinned manifest. Never open it.
    if manifest.get("original/source/ComboDrugGrowth_Nov2017.zip") != SOURCE:
        raise ValueError("Unexpected original source SHA-256")
    rosters = [f"{part}/{site}_roster.csv.gz" for part in ("original", "original/analog", "held")]
    for name in ["meta.pkl", f"{site}.pkl", *rosters]:
        if file_digest(folder / name) != manifest.get(name):
            raise ValueError(f"Unexpected SHA-256 for {name}")
    base, analog, held = (pd.read_csv(folder / name, dtype=str) for name in rosters)
    return (pd.read_pickle(folder / "meta.pkl"), pd.read_pickle(folder / f"{site}.pkl"),
            pd.concat([base, analog], ignore_index=True), held)


def _geometry(rows, grid):
    # Rebuild from every valid source row, including levels outside the central 3x3.
    combo = rows.loc[rows["second"].notna(), [*KEY, "a", "b", "record"]]
    rebuilt = matrices(combo)
    if (not rebuilt[WELLS].equals(grid[WELLS])
            or not rebuilt[KEY].astype(str).equals(grid[KEY].astype(str))):
        raise ValueError("Grid membership, order or dose ranks disagree with the source metadata")
    if not np.allclose(rebuilt[["a", "b"]], grid[["a", "b"]], rtol=0, atol=1e-12):
        raise ValueError("Dose spacing disagrees with metadata")
    ids = grid[WELLS].to_numpy().ravel()
    if not pd.Index(ids).is_unique:
        raise ValueError("Overlapping well IDs")
    # These fields were not part of the original grouping key.
    for field in ("lot1", "lot2", "au", "bu", "date"):
        values = rows.loc[ids, field].to_numpy().reshape(-1, 9)
        if not (values == values[:, :1]).all() or pd.isna(values[:, 0]).any():
            raise ValueError(f"Inconsistent {field} within a grid")
    if not np.array_equal(grid.date, rows.loc[grid.center, "date"]):
        raise ValueError("Grid date disagrees with source")


def _monotherapy(rows, eligible):
    # Check keys only. No numerical measurements are needed to enroll these grids.
    fields = ["experiment", "line", "first", "lot1", "a", "au"]
    mono = pd.MultiIndex.from_frame(rows.loc[rows["second"].isna(), fields])
    diagonal = eligible[["r0", "center", "r7"]].to_numpy().ravel()
    for axis in (fields, ["experiment", "line", "second", "lot2", "b", "bu"]):
        required = pd.MultiIndex.from_frame(rows.loc[diagonal, axis])
        missing = (~required.isin(mono)).sum()
        if missing:
            raise ValueError(f"Missing {missing} {axis[2]} monotherapy matches")


def _seen(grid, old, fields):
    return pd.MultiIndex.from_frame(grid[fields]).isin(pd.MultiIndex.from_frame(old[fields]))


def audit(folder: Path, site: str) -> dict:
    """Verify all previous assignments and disjoint off-center IDs for one site."""
    if site not in EXPECTED:
        raise ValueError("Expected FF or FG")
    meta, grid, old, held = _verified_inputs(folder, site)
    if not meta.index.is_unique or not np.array_equal(meta.index, meta.record):
        raise ValueError("Original record IDs are duplicated or misaligned")
    rows = meta.loc[meta.site == site]
    if not rows.valid.eq("Y").all():
        raise ValueError("Invalid source row")
    _geometry(rows, grid)
    pairs = ["/".join(sorted(pair)) for pair in zip(grid["first"], grid["second"])]
    if not np.array_equal(grid.pair, pairs):
        raise ValueError("Incorrect unordered pair")

    # Both previous rosters may identify extra training grids on the same plates.
    prior = grid.loc[grid.center.isin(old.center.astype(int))]
    cols = [*KEY, "pair", *NEIGHBORS]
    actual = prior.set_index("center")[cols].sort_index().astype(str)
    expected = old.astype({"center": int}).set_index("center")[cols].sort_index()
    if not actual.equals(expected):
        raise ValueError("Previous roster IDs do not agree with the restored grids")
    training = _seen(grid, prior, PLATE)
    if (not np.array_equal(grid.newplate, ~training)
            or not np.array_equal(grid.new, ~grid.center.isin(prior.center))
            or not np.array_equal(grid.newpair, ~grid.pair.isin(prior.pair))):
        raise ValueError("Historical plate or pair assignments disagree")
    repeated = ~training & _seen(grid, grid.loc[training], ["line", "pair"])
    receiving = grid.loc[~training & ~repeated]
    counts = int(training.sum()), int(repeated.sum()), len(receiving)
    if counts != EXPECTED[site]:
        raise ValueError(f"Unexpected {site} grid counts {counts}")
    if not receiving[held.columns].reset_index(drop=True).astype(str).equals(held):
        raise ValueError("Held roster membership or ordering disagrees")
    _monotherapy(rows, grid.loc[~repeated])

    # Protect against the full earlier projection, including calibration centers
    # outside the two old rosters and every single-agent measurement.
    neighbors = receiving[NEIGHBORS].to_numpy().ravel()
    excluded = np.concatenate([old[WELLS].to_numpy(int).ravel(), grid.center.to_numpy(),
                               rows.index[rows["second"].isna()].to_numpy()])
    if pd.Index(neighbors).isin(excluded).any():
        raise ValueError("Off-center ID overlaps a previous measurement")
    return dict(training=counts[0], repeated=counts[1], held=counts[2], off_center=len(neighbors),
                old_roster=len(old), held_plates=len(receiving[PLATE].drop_duplicates()),
                held_pairs=int(receiving.pair.nunique()), held_lines=int(receiving.line.nunique()))
