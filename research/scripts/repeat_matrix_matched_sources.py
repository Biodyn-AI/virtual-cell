"""Find measured oncology dose-matrix designs shared with the two external studies."""

import argparse
import json
from pathlib import Path
import pandas as pd
from repeat_matrix_helsinki_metadata import token

# Studies whose original matrix screens used human cancer cells.
HUMAN = {
    "ALMANAC",
    "ONEIL",
    "NCATS_ES(NAMPT + PARP)",
    "NCATS_ES(FAKI/AURKI)",
    "NCATS_DIPG",
    "NCATS_2D_3D",
    "NCATS_ATL",
    "MATHEWS",
    "FORCINA",
    "CLOUD",
}
FIELDS = [
    "block_id",
    "conc_r",
    "conc_c",
    "drug_row",
    "drug_col",
    "drug_row_cid",
    "drug_col_cid",
    "cell_line_name",
    "study_name",
]


def verified_pairs(folder):
    raw = json.loads((folder / "pubchem_ids.json").read_text())
    cid_key = {}
    name_key = {}
    for name, r in raw.items():
        p = r.get("properties", [])
        keys = {v["InChIKey"].split("-")[0] for v in p if "InChIKey" in v}
        if len(keys) == 1:
            key = keys.pop()
            name_key[token(name)] = key
            cid_key.update({v["CID"]: key for v in p})
    h = pd.read_csv(
        folder / "matrix_metadata_roster.csv.gz", usecols=["first", "second"]
    )
    s = pd.concat(
        [
            pd.read_csv(f, usecols=["lib1_name", "lib2_name"])
            for f in (folder / "sanger_annotation").glob("*.csv")
        ]
    )
    known = {}
    for label, table, cols in (
        ("Helsinki", h, ["first", "second"]),
        ("Sanger", s, ["lib1_name", "lib2_name"]),
    ):
        for a, b in table[cols].drop_duplicates().itertuples(index=False, name=None):
            pair = tuple(
                sorted((name_key.get(token(a), ""), name_key.get(token(b), "")))
            )
            if all(pair):
                known.setdefault(pair, set()).add(label)
    return cid_key, name_key, known


def search(file, folder, dest):
    cid_key, name_key, pairs = verified_pairs(folder)
    selected = []
    for frame in pd.read_csv(file, usecols=FIELDS, chunksize=200000, low_memory=False):
        frame = frame.loc[
            frame.study_name.isin(HUMAN) & ~frame.study_name.isin(["ALMANAC", "ONEIL"])
        ]
        if frame.empty:
            continue
        roster = frame[
            ["drug_row", "drug_col", "drug_row_cid", "drug_col_cid"]
        ].drop_duplicates()
        matched = []
        for a, b, ia, ib in roster.itertuples(index=False, name=None):
            if not isinstance(a, str) or not isinstance(b, str):
                continue
            ka = cid_key.get(ia) or name_key.get(token(a))
            kb = cid_key.get(ib) or name_key.get(token(b))
            if ka and kb and tuple(sorted((ka, kb))) in pairs:
                matched.append(
                    (
                        a,
                        b,
                        "/".join(sorted((ka, kb))),
                        "+".join(sorted(pairs[tuple(sorted((ka, kb)))])),
                    )
                )
        if matched:
            eligible = pd.DataFrame(
                matched, columns=["drug_row", "drug_col", "verified_pair", "other_lab"]
            ).drop_duplicates()
            selected.append(
                frame.merge(
                    eligible, on=["drug_row", "drug_col"], validate="many_to_one"
                )
            )
    fields = [
        "study_name",
        "block_id",
        "cell_line_name",
        "drug_row",
        "drug_col",
        "verified_pair",
        "other_lab",
    ]
    output = []
    if selected:
        for keys, g in pd.concat(selected).groupby(fields, sort=False):
            coords = set(zip(g.conc_r, g.conc_c))
            ax = sorted({v for v, w in coords if v > 0 and w > 0})
            bx = sorted({w for v, w in coords if v > 0 and w > 0})
            if len(ax) < 3 or len(bx) < 3 or len(coords) != len(g):
                continue
            if not all((a, b) in coords for a in ax for b in bx):
                continue
            sides = all((a, 0) in coords for a in ax) and all(
                (0, b) in coords for b in bx
            )
            output.append(
                dict(
                    zip(fields, keys),
                    positive_rows=len(ax),
                    positive_columns=len(bx),
                    measured_mono_axes=sides,
                )
            )
    result = pd.DataFrame(
        output,
        columns=[*fields, "positive_rows", "positive_columns", "measured_mono_axes"],
    )
    result.to_csv(dest / "matched_designs.csv.gz", index=False)
    return {
        "columns_selected": FIELDS,
        "measured_response_columns": 0,
        "cancer_studies_considered": sorted(HUMAN - {"ALMANAC", "ONEIL"}),
        "complete_dose_matrices": len(result),
        "coverage": {
            str(k): {
                "blocks": len(g),
                "pairs": g.verified_pair.nunique(),
                "cell_models": g.cell_line_name.nunique(),
                "with_both_mono_axes": int(g.measured_mono_axes.sum()),
            }
            for k, g in result.groupby(["study_name", "other_lab"])
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("helsinki", type=Path)
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    (opt.out / "matched_coverage.json").write_text(
        json.dumps(search(opt.raw, opt.helsinki, opt.out), indent=2) + "\n"
    )
