"""Independently replay authorized off-center NCI outcomes from a verified ZIP."""

import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROSTER = ["center", "line", "pair", "date", "experiment", "plate", "first", "second"]
LABELS = ("SCREENER", "STUDY", "PLATE", "CELLNAME", "NSC1", "NSC2", "TESTDATE", "VALID")
CHEMISTRY = ("SAMPLE1", "SAMPLE2", "CONCUNIT1", "CONCUNIT2")
OFF_CENTER = (0, 1, 2, 3, 5, 6, 7, 8)


def _records(archive, member, positions, fields):
    """Project only named fields at zero-based CSV record numbers, excluding the header."""
    pending = positions.copy()
    with (
        archive.open(member) as binary,
        io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream,
    ):
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if any(header.count(name) != 1 for name in fields):
            raise ValueError("Missing or repeated NCI column")
        columns = [header.index(name) for name in fields]
        for record, row in enumerate(reader):
            position = pending.pop(record, None)
            if position is None:
                continue
            if len(row) != len(header):
                raise ValueError(f"Malformed NCI record {record}")
            yield position, tuple(row[col] for col in columns)
            if not pending:
                return
    raise ValueError(f"Missing {len(pending)} requested records")


def _geometry(archive, member, positions, labels):
    # Validate all nine positions before even selecting the growth column.
    doses = np.empty((len(labels), 9, 2), dtype=np.float64)
    samples = {}
    fields = (*LABELS, *CHEMISTRY, "CONC1", "CONC2")
    for (i, slot), row in _records(archive, member, positions, fields):
        if row[:len(LABELS)] != labels[i]:
            raise ValueError(f"Physical or treatment label mismatch at grid {i}, slot {slot}")
        sample = row[len(LABELS):-2]
        first_sample = samples.setdefault(i, sample)
        if not all(s.strip() for s in sample) or sample != first_sample:
            raise ValueError(f"Missing or inconsistent lots or concentration units at grid {i}")
        doses[i, slot] = float(row[-2]), float(row[-1])

    if not np.isfinite(doses).all() or (doses <= 0).any():
        raise ValueError("Concentrations must be positive and finite")
    cube = doses.reshape(len(labels), 3, 3, 2)
    a, b = cube[..., 0], cube[..., 1]
    if (not (a == a[:, :, :1]).all() or not (b == b[:, :1, :]).all()
            or not (np.diff(a[:, :, 0], axis=1) > 0).all()
            or not (np.diff(b[:, 0, :], axis=1) > 0).all()):
        raise ValueError("Invalid dose geometry or off-center order")


def verify_outcomes(source: Path, site: str, roster: pd.DataFrame,
                    ids: np.ndarray, values: np.ndarray) -> None:
    """Raise ValueError on a mismatch. The caller authorizes and verifies the source."""
    if (site not in ("FF", "FG") or roster.empty or not roster.columns.is_unique
            or not set(ROSTER).issubset(roster.columns)):
        raise ValueError("Expected FF or FG and a complete roster")
    if (ids.shape != (len(roster), 8) or ids.dtype.kind not in "iu" or (ids < 0).any()
            or values.shape != ids.shape or values.dtype != np.float64
            or not np.isfinite(values).all()):
        raise ValueError("Expected eight nonnegative integer IDs and finite float64 values per grid")
    if roster.duplicated(["experiment", "plate", "line", "first", "second"]).any():
        raise ValueError("Duplicate physical grid")

    positions, labels = {}, []
    for i, row in enumerate(roster[ROSTER].itertuples(index=False)):
        if not all(isinstance(s, str) and s.strip() for s in row):
            raise ValueError(f"Invalid roster fields at grid {i}")
        if (row.pair != "/".join(sorted((row.first, row.second)))
                or not row.center.isascii() or not row.center.isdecimal()):
            raise ValueError(f"Incorrect pair or center ID at grid {i}")
        labels.append((site, row.experiment, row.plate, row.line, row.first, row.second,
                       row.date, "Y"))
        positions[int(row.center)] = (i, 4)
        for record, slot in zip(ids[i], OFF_CENTER):
            positions[int(record)] = (i, slot)
    if len(positions) != 9 * len(roster):
        raise ValueError("Duplicate record or center overlap")

    with ZipFile(source) as archive:
        members = [member for member in archive.infolist() if not member.is_dir()]
        if len(members) != 1:
            raise ValueError("Expected exactly one NCI source file")
        _geometry(archive, members[0], positions, labels)
        neighbors = {record: pos for record, pos in positions.items() if pos[1] != 4}
        for (i, slot), (raw,) in _records(archive, members[0], neighbors, ("PERCENTGROWTH",)):
            if float(raw) != values[i, OFF_CENTER.index(slot)]:
                raise ValueError(f"Growth mismatch at grid {i}, slot {slot}")
