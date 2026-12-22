"""Recover observed sister histories from four independent lineage studies."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat

AGES = np.arange(8, 37, 4)


def partition(recording, families):
    unique = sorted(
        set(families),
        key=lambda f: hashlib.sha256(
            f"paired-clock-v1/{recording}/{f}".encode()
        ).digest(),
    )
    if len(unique) < 6:
        raise ValueError(f"{recording} has too few independent families")
    selected = set(unique[: max(4, int(np.ceil(0.25 * len(unique))))])
    return np.array([f in selected for f in families])


def visits(pairs):
    features = []
    truths = []
    origin = []
    for i, (end1, event1, end2, event2) in enumerate(pairs):
        for daughter, (stop, split, sibling, sib_event) in enumerate(
            ((end1, event1, end2, event2), (end2, event2, end1, event1))
        ):
            for age in AGES:
                # A cell can be forecast only while both histories are observable,
                # allowing an already divided sister to contribute her known time.
                if stop <= age or (sibling < age and not sib_event):
                    continue
                sister_time = sibling if sib_event and sibling <= age else np.nan
                features.append((age, sister_time))
                outcome = (
                    1.0
                    if split and stop <= age + 6
                    else 0.0
                    if stop >= age + 6
                    else np.nan
                )
                truths.append(outcome)
                origin.append((i, daughter, int(age)))
    return (
        np.asarray(features).reshape(-1, 2),
        np.asarray(truths),
        np.asarray(origin, dtype=int).reshape(-1, 3),
    )


def hct_pairs(lineage, division):
    records = []
    for frame in range(1, lineage.shape[1] - 1):
        for parent in set(lineage[division[:, frame] == 1, frame]):
            rows = np.flatnonzero(
                (lineage[:, frame] == parent) & (division[:, frame] == 1)
            )
            branches = sorted(set(lineage[rows, frame + 1]) - {0})
            if len(branches) != 2:
                continue
            roots = {
                int(row[np.flatnonzero(row > 0)[0]])
                for row in lineage[rows, : frame + 1]
            }
            if len(roots) != 1 or parent <= 0:
                continue
            values = []
            for branch in branches:
                leaves = rows[lineage[rows, frame + 1] == branch]
                # Terminal-path rows represent the *same* cell prior to division.
                subsequent = np.flatnonzero(
                    np.any(division[leaves, frame + 1 :] == 1, axis=0)
                )
                tracked = np.flatnonzero(
                    np.any(lineage[leaves, frame + 1 :] == branch, axis=0)
                )
                if subsequent.size:
                    elapsed = int(subsequent[0]) + 1
                    event = 1
                else:
                    elapsed = int(tracked[-1]) + 1
                    event = 0
                values.extend((elapsed * 0.5, event))
            records.append(
                ["HCT116", f"hct/{roots.pop()}", f"{frame}/{parent}", *values]
            )
    return records


def hct(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    # Index zero is time zero. Frame 100 would coincide with drug addition.
    li = np.asarray(list(book["Lineage"].values), int)[:, :100]
    events = np.asarray(list(book["Divisions"].values), int)[:, :100]
    book.close()
    return hct_pairs(li, events)


def tet(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    out = []
    for sheet in book:
        rows = iter(sheet.values)
        header = [str(s or "").strip() for s in next(rows)]
        for row in rows:
            cols = dict(zip(header, row))
            pair = []
            if cols.get("Mother ID") is None:
                continue
            for sibling in (1, 2):
                prefix = f"Sibling {sibling} "

                def number(key):
                    v = cols[prefix + key]
                    return np.nan if v is None else float(v)

                observations = np.array(
                    [
                        number("cycle length"),
                        number("time to death"),
                        number("time to cell loss"),
                    ]
                )
                if np.isfinite(observations).sum() != 1:
                    break
                end = observations[np.isfinite(observations)][0]
                pair.extend((end, int(np.isfinite(observations[0]))))
            if len(pair) == 4 and min(pair[0], pair[2]) >= 0:
                out.append(
                    [
                        sheet.title,
                        f"{sheet.title}/{cols['Lineage ID']}",
                        str(cols["Mother ID"]),
                        *pair,
                    ]
                )
    book.close()
    return out


def min_study(folder):
    out = []
    for path in sorted(folder.glob("cellinfo_*.mat")):
        cells = np.atleast_1d(
            loadmat(
                path, squeeze_me=True, struct_as_record=False, variable_names=["cells"]
            )["cells"]
        )
        children = {}
        for parent, cell in enumerate(cells, 1):
            ids = np.atleast_1d(cell.daughter).astype(int).ravel()
            if (
                len(ids) != 2
                or len(set(ids)) != 2
                or ids.min() <= 0
                or ids.max() > len(cells)
            ):
                continue
            birth = int(cell.last_mito)
            if birth != int(cell.trace_end) + 1:
                continue
            if all(
                int(cells[i - 1].mother) == parent
                and birth
                == int(cells[i - 1].trace_start)
                == int(cells[i - 1].first_mito)
                for i in ids
            ):
                children[parent] = (birth, ids)
        parent_of = {int(d): p for p, (_, ds) in children.items() for d in ds}
        for parent, (birth, ds) in children.items():
            root = parent
            while root in parent_of:
                root = parent_of[root]
            pair = []
            for child in ds:
                end = (
                    children[child][0]
                    if child in children
                    else int(cells[child - 1].trace_end)
                )
                pair.extend(((end - birth) / 5.0, int(child in children)))
            out.append([path.stem, f"{path.stem}/{root}", str(parent), *pair])
    return out


def clemson(folder):
    from rb_lineage_division import track_history

    out = []
    for path in sorted(folder.glob("*.csv")):
        tracks, parents, born, divided, children = track_history(path, np.inf)
        for parent, ds in children.items():
            if parent not in divided:
                continue
            pair = []
            for d in sorted(ds):
                pair.extend(
                    ((divided.get(d, max(tracks[d])) - born[d]), int(d in divided))
                )
            out.append(
                [
                    path.stem,
                    f"{path.stem}/" + "/".join(parent[:-1]),
                    str(parent[-1]),
                    *pair,
                ]
            )
    return out


def source_arrays(rows):
    if len({tuple(r[:3]) for r in rows}) != len(rows):
        raise ValueError("Duplicate physical sister pair")
    return np.asarray([r[:3] for r in rows], str), np.array(
        [r[3:] for r in rows], float
    )


def prepare(root, out):
    original = root / "source-archives"
    sources = out / "source"
    summary = {}
    history = {}
    for name, rows in [
        ("min", min_study(original / "2026-11-27-cycle-transfer/raw/min")),
        ("clemson", clemson(original / "2026-11-27-rb-lineage/lineages")),
    ]:
        ident, values = source_arrays(rows)
        history[name + "_id"] = ident
        history[name + "_pairs"] = values
        summary[name] = dict(pairs=len(values), families=len(set(ident[:, 1])))
    np.savez_compressed(out / "development.npz", **history)
    for name, rows in [
        ("hct", hct(sources / "hct.xlsx")),
        ("tet", tet(sources / "tet.xlsx")),
    ]:
        ident, pairs = source_arrays(rows)
        calibrate = np.zeros(len(rows), bool)
        for arm in np.unique(ident[:, 0]):
            mask = ident[:, 0] == arm
            calibrate[mask] = partition(arm, ident[mask, 1])
        x, y, index = visits(pairs[~calibrate])
        lab = ident[~calibrate][index[:, 0]]
        keys = np.array(
            [
                "|".join((*map(str, ident[~calibrate][i]), str(d), str(age)))
                for i, d, age in index
            ]
        )
        np.savez_compressed(
            out / f"{name}_inputs.npz",
            cal_id=ident[calibrate],
            cal_pairs=pairs[calibrate],
            x=x,
            groups=lab[:, 1],
            rep=lab[:, 0],
            keys=keys,
        )
        np.savez_compressed(out / f"{name}_outcomes.npz", observed=y, keys=keys)
        summary[name] = dict(
            pairs=len(rows),
            cal_pairs=int(calibrate.sum()),
            known_birth_query_rows=len(x),
            cal_families=len(set(ident[calibrate, 1])),
            held_families=len(set(lab[:, 1])),
            recordings=np.unique(ident[:, 0]).tolist(),
        )
    (out / "cohorts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.root, a.out)
