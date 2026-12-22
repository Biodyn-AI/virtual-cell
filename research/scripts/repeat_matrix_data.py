"""Form a blinded one-hole dose grid from the authors' NCI and Merck measurements."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ["site", "experiment", "plate", "line", "first", "second"]
NEIGHBORS = [f"r{i}" for i in range(8)]
NCI_FIELDS = {
    "SCREENER": "site",
    "STUDY": "experiment",
    "PLATE": "plate",
    "CELLNAME": "line",
    "NSC1": "first",
    "NSC2": "second",
    "CONC1": "a",
    "CONC2": "b",
}
SITES = ("1A", "FF", "FG", "Merck")


def matrices(frame):
    """Choose one complete three-dose neighborhood on each axis using dose metadata alone."""
    frame = frame.dropna(subset=KEY + ["a", "b"])
    frame = frame[(frame.a > 0) & (frame.b > 0)].copy()
    group = frame.groupby(KEY, observed=True, sort=False).ngroup()
    # Dose ranks are independent of measurement order and orientations in the deposit.
    ranks = (
        frame[["a", "b"]].groupby(group, sort=False).rank(method="dense").astype(int)
    )
    lengths = ranks.groupby(group, sort=False).transform("max")
    offsets = ranks - ((lengths + 1) // 2)
    include = (lengths >= 3).all(axis=1) & (offsets.abs() <= 1).all(axis=1)
    frame = frame.loc[include].assign(
        group=group[include],
        index=3 * (offsets.a[include] + 1) + offsets.b[include] + 1,
    )
    unique = ~frame.duplicated(["group", "index"], keep=False)
    finite_groups = frame[unique].groupby("group", sort=False).size()
    valid = finite_groups.index[finite_groups.eq(9)]
    frame = frame[frame.group.isin(valid)]
    order = [*range(4), 5, 6, 7, 8]
    records = frame.pivot(index="group", columns="index", values="record").reindex(
        columns=range(9)
    )
    ids = frame.drop_duplicates("group").set_index("group")[KEY]
    for axis, levels in [("a", [0, 3, 6]), ("b", [0, 1, 2])]:
        doses = (
            frame[frame["index"].isin(levels)]
            .pivot(index="group", columns="index", values=axis)
            .reindex(columns=levels)
        )
        lo, mid, hi = np.log(doses.to_numpy()).T
        ids[axis] = pd.Series((mid - lo) / (hi - lo), index=doses.index)
    out = ids.join(records[order].set_axis(NEIGHBORS, axis=1)).join(
        records[4].rename("center")
    )
    return out.reset_index(drop=True)


def merck_rows(source, end_column):
    from openpyxl import load_workbook

    # This OOXML workbook has a historical .xls suffix.
    with source.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            yield from workbook.active.iter_rows(
                min_row=2, max_col=end_column, values_only=True
            )
        finally:
            workbook.close()


def source_metadata(root, site):
    if site == "Merck":
        rows = (
            (str(b), str(b), str(c), str(da), str(db), a, d, i)
            for i, (b, c, da, a, db, d) in enumerate(
                merck_rows(root / "oneil_combination.xls", 6)
            )
        )
        return pd.DataFrame.from_records(
            rows, columns=[*KEY[1:], "a", "b", "record"]
        ).assign(site=site)
    frames = []
    for block in pd.read_csv(
        root / "ComboDrugGrowth_Nov2017.zip",
        usecols=[*NCI_FIELDS, "VALID"],
        chunksize=150000,
        dtype={k: "str" for k in NCI_FIELDS if k not in ("CONC1", "CONC2")},
    ):
        block = block[
            (block.SCREENER == site) & block.NSC2.notna() & (block.VALID == "Y")
        ]
        frames.append(
            block.rename(columns=NCI_FIELDS).assign(record=block.index)[
                [*KEY, "a", "b", "record"]
            ]
        )
    return pd.concat(frames, ignore_index=True)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def roster(root, site):
    metadata = source_metadata(root / "source", site)
    if site == "1A":
        # Frederick placed different concentrations of the second agent on
        # different plates within one experiment. Preserve the physical set.
        assay = [key for key in KEY if key != "plate"]
        layout = metadata[assay + ["plate"]].drop_duplicates()
        plate_sets = layout.groupby(assay, sort=False).plate.agg(
            lambda p: "|".join(sorted(p))
        )
        metadata = metadata.drop(columns="plate").merge(
            plate_sets, on=assay, validate="many_to_one"
        )
    rows = matrices(metadata)
    if rows.empty:
        raise ValueError(f"No complete three-by-three dose grid in {site}")
    if rows.duplicated(KEY).any():
        raise ValueError("A physical matrix has more than one assignment")
    rows["pair"] = [
        "/".join(sorted((a, b))) for a, b in zip(rows["first"], rows["second"])
    ]
    rows["anchor"] = [
        int(digest("matrix-role-v1/" + q)[:12], 16) % 4 == 0 for q in rows.pair
    ]
    rows["id"] = [
        digest("matrix-physical-v1/" + json.dumps(list(k), ensure_ascii=True))
        for k in rows[KEY].itertuples(index=False, name=None)
    ]
    rows = rows.sort_values("id")
    selected = pd.concat(
        [rows[rows.anchor].head(512), rows[~rows.anchor].head(8192)], ignore_index=True
    )
    selected.to_csv(root / f"{site}_roster.csv.gz", index=False)
    return dict(
        eligible=len(rows),
        calibration=int(selected.anchor.sum()),
        issued=int((~selected.anchor).sum()),
        experiments=int(selected.experiment.nunique()),
        plates=(
            None
            if site == "Merck"
            else len(
                {
                    (e, p)
                    for e, v in selected[["experiment", "plate"]].itertuples(
                        index=False, name=None
                    )
                    for p in v.split("|")
                }
            )
        ),
        plate_sets=(
            None
            if site == "Merck"
            else int(selected[["experiment", "plate"]].drop_duplicates().shape[0])
        ),
        pairs=int(selected.pair.nunique()),
    )


def read_responses(root, site, indices):
    indices = set(map(int, indices))
    if site == "Merck":
        # Merck reports proportions viable. Preserve four physical replicate signals when available.
        observed = {}
        import zipfile
        from lxml import etree

        with (
            zipfile.ZipFile(root / "oneil_combination.xls") as archive,
            archive.open("xl/worksheets/sheet1.xml") as source,
        ):
            tag = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
            for _, row in etree.iterparse(source, events=("end",), tag=tag + "row"):
                index = int(row.get("r")) - 2
                if index in indices:
                    values = []
                    for cell in row.iterchildren(tag + "c"):
                        if cell.get("r").rstrip("0123456789") in ("H", "I", "J", "K"):
                            field = cell.findtext(tag + "v")
                            if field is not None and cell.get("t") not in {
                                "s",
                                "e",
                                "inlineStr",
                            }:
                                values.append(float(field))
                    values = np.asarray(values)
                    usable = values[np.isfinite(values)]
                    observed[index] = (
                        100 * float(usable.mean()) if usable.size else np.nan
                    )
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
        return observed
    # Skip disallowed records before parsing any treatment response.
    order = sorted(indices)
    values = pd.read_csv(
        root / "ComboDrugGrowth_Nov2017.zip",
        usecols=["PERCENTGROWTH"],
        skiprows=lambda line: line > 0 and line - 1 not in indices,
    )
    if len(values) != len(order):
        raise ValueError("Source response row count changed")
    return dict(zip(order, values.PERCENTGROWTH))


def extract(root, site, stage, source=None):
    rows = pd.read_csv(
        root / f"{site}_roster.csv.gz", dtype={k: str for k in [*KEY, "pair", "id"]}
    )
    anchor = rows.anchor.to_numpy(bool)
    if stage == "truth":
        receipt = json.loads((root / "release.json").read_text())
        if site not in receipt or any(
            file_digest(root / name) != v for name, v in receipt[site].items()
        ):
            raise ValueError("Changed sealed predictions")
        allowed = rows.loc[~anchor, "center"]
    else:
        allowed = np.r_[rows[NEIGHBORS].to_numpy().ravel(), rows.loc[anchor, "center"]]
        if set(allowed) & set(rows.loc[~anchor, "center"]):
            raise ValueError("A held center overlaps an allowed source row")
    values = read_responses(
        root / "source" if source is None else source, site, allowed
    )
    if stage == "truth":
        np.savez_compressed(
            root / f"{site}_truth.npz",
            ids=rows.id[~anchor].to_numpy(str),
            y=rows.center[~anchor].map(values).to_numpy(float),
        )
        return
    inputs = np.c_[rows[NEIGHBORS].apply(lambda s: s.map(values)), rows[["a", "b"]]]
    y = rows.center.map(values).to_numpy(float)
    if np.isfinite(y[~anchor]).any():
        raise ValueError("Held centers appeared during input preparation")
    np.savez_compressed(
        root / f"{site}_inputs.npz",
        x=inputs,
        y=y,
        anchor=anchor,
        ids=rows.id.to_numpy(str),
        **{k: rows[k].to_numpy(str) for k in ("pair", "line", "experiment", "plate")},
    )


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["registry", "inputs", "truth"])
    p.add_argument("root", type=Path)
    p.add_argument("sites", nargs="+", choices=SITES)
    args = p.parse_args()
    for site in args.sites:
        if args.stage == "registry":
            registry = roster(args.root, site)
            (args.root / f"{site}_registry.json").write_text(
                json.dumps(registry, indent=2) + "\n"
            )
            print(site, registry, flush=True)
        else:
            extract(args.root, site, args.stage)
