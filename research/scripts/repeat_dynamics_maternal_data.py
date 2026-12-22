"""Construct signed, physically separated recordings for the maternal-clock transfer test."""

import argparse
import ast
import json
from pathlib import Path
import sys
import numpy as np

from repeat_dynamics_data import visits, hct, tet


def extended_visits(pairs):
    x, y, index = visits(pairs[:, :4])
    return np.column_stack((x, pairs[index[:, 0], 4])), y, index


def physical_recording(filename):
    return filename.split("_")[0]


def enriched_tet(path):
    from openpyxl import load_workbook

    pulled = tet(path)
    book = load_workbook(path, read_only=True, data_only=True)
    by_parent = {}
    by_child = {}
    norm = lambda x: str(int(float(x)))
    for s in book:
        rows = iter(s.values)
        header = [str(k or "").strip() for k in next(rows)]
        for row in rows:
            d = dict(zip(header, row))
            if d.get("Mother ID") is None:
                continue
            pid = norm(d["Mother ID"])
            by_parent[s.title, pid] = d["Mother cycle length"]
            for side in (1, 2):
                k = norm(d[f"Sibling {side} ID"])
                raw = d[f"Sibling {side} cycle length"]
                by_child[s.title, k] = float(raw) if raw is not None else np.nan
    book.close()
    out = []
    for rep, group, key, *pair in pulled:
        pid = norm(key)
        mother = by_child.get((rep, pid), np.nan)
        if np.isfinite(mother):
            expected = by_parent[rep, pid]
            if (
                expected is not None
                and np.isfinite(float(expected))
                and not np.isclose(mother, float(expected))
            ):
                raise ValueError("Inconsistent witnessed mother")
        if min(pair[0], pair[2]) >= 0:
            out.append([rep, group, pid, *pair, mother])
    return out


def enriched_hct(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    li = np.asarray(list(book["Lineage"].values), int)[:, :100]
    events = np.asarray(list(book["Divisions"].values), int)[:, :100]
    book.close()
    birth = {}
    out = []
    for record in hct(path):
        frame, raw_parent = map(float, record[2].split("/"))
        t = int(frame)
        pid = int(raw_parent)
        who = (record[1], pid)
        prior = birth.get(who)
        out.append([*record, np.nan if prior is None else 0.5 * (t - prior)])
        rows = (li[:, t] == pid) & (events[:, t] == 1)
        for d in set(li[rows, t + 1]) - {0}:
            birth[record[1], int(d)] = t
    return out


def authors_file_groups(path):
    tree = ast.parse(path.read_text())
    out = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if (
            not isinstance(call.func, ast.Name)
            or call.func.id != "load_replicate_groups"
        ):
            continue
        name = stmt.targets[0].elts[0].id
        for group in ast.literal_eval(call.args[0]):
            for f in group:
                if f in out:
                    raise ValueError("A physical field has been repeated")
                out[f] = name
    return out


def au(root):
    sys.path.insert(0, str(root))
    from lineage.LineageInputOutput import import_exp_data

    registry = authors_file_groups(root / "lineage/Lineage_collections.py")
    groups = {}
    for file, condition in sorted(registry.items()):
        plate = physical_recording(file)
        trees = import_exp_data(root / "lineage/data/LineageData" / (file + ".xlsx"))
        for i, cells in enumerate(trees):
            for j, mother in enumerate(cells):
                if mother.left is None or mother.right is None:
                    continue
                duration = (
                    np.nansum(mother.obs[2:4]) if mother.parent is not None else np.nan
                )
                pair = []
                for cell in (mother.left, mother.right):
                    obs = cell.obs
                    if not np.isfinite(obs[2:4]).any():
                        break
                    pair.extend(
                        (float(np.nansum(obs[2:4])), int(obs[1] == 1 and obs[5] == 1))
                    )
                if len(pair) == 4:
                    groups.setdefault(condition, []).append(
                        [plate, f"{file}/tree{i}", str(j), *pair, duration]
                    )
    return groups


def arrays(rows):
    ident = np.asarray([r[:3] for r in rows], str)
    values = np.asarray([r[3:] for r in rows], float)
    if len(set(map(tuple, ident))) != len(ident):
        raise ValueError("Duplicate physical pair")
    if not np.isfinite(values[:, :4]).all() or np.any(values[:, :4] < 0):
        raise ValueError("Invalid follow-up")
    return ident, values


def prepare(folder):
    source = folder / "source"
    history = {}
    for name, rows in [
        ("hct", enriched_hct(source / "hct.xlsx")),
        ("tet", enriched_tet(source / "tet.xlsx")),
    ]:
        ident, vals = arrays(rows)
        history[name + "_id"] = ident
        history[name + "_pairs"] = vals
    np.savez_compressed(folder / "maternal_development.npz", **history)
    panels = au(source / "au565")
    for s in ("-myc", "rap"):
        panels["tet_" + s] = [
            r for r in enriched_tet(source / "tet_perturbed.xlsx") if r[0].startswith(s)
        ]
    manifest = {}
    for condition, rows in panels.items():
        ident, vals = arrays(rows)
        reps = sorted(set(ident[:, 0]))
        cal = ident[:, 0] == reps[0]
        if len(reps) < 2:
            raise ValueError("No independent recording")
        q, y, index = extended_visits(vals[~cal])
        where = ident[~cal][index[:, 0]]
        keys = np.array(
            [
                "|".join((*map(str, ident[~cal][i]), str(d), str(age)))
                for i, d, age in index
            ]
        )
        np.savez_compressed(
            folder / f"maternal_{condition}_inputs.npz",
            cal_pairs=vals[cal],
            cal_id=ident[cal],
            x=q,
            groups=where[:, 1],
            rep=where[:, 0],
            keys=keys,
        )
        np.savez_compressed(
            folder / f"maternal_{condition}_outcomes.npz", observed=y, keys=keys
        )
        manifest[condition] = dict(
            calibration=reps[0],
            held=reps[1:],
            cal_pairs=int(cal.sum()),
            cal_families=len(set(ident[cal, 1])),
            held_pairs=int((~cal).sum()),
            held_families=len(set(where[:, 1])),
            observed_mother_visits=int(np.isfinite(q[:, 2]).sum()),
        )
    (folder / "maternal_cohorts.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    prepare(args.folder)
