"""Find independent source wells for already registered Sanger query doses using only design fields."""

import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from repeat_matrix_viability_data import NEIGHBORS, SKEY, sanger_tables


def key(cell, a, b, ca, cb):
    # The physical response is unchanged when the two drug coordinate axes swap.
    pair = sorted(((a, round(float(ca), 10)), (b, round(float(cb), 10))))
    return (int(cell), tuple(pair))


def match(matrix, viability):
    folder = matrix / "external_metadata/helsinki/sanger_annotation"
    lookup = {}
    for path in sorted(folder.glob("*.csv")):
        fields = ["lib1_ID", "lib1_name", "lib2_ID", "lib2_name"]
        for a, da, b, db in (
            pd.read_csv(path, usecols=fields)[fields]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ):
            for i, n in ((a, da), (b, db)):
                if lookup.setdefault(i, n) != n:
                    raise ValueError("Ambiguous native compound ID")
    roster = pd.read_csv(viability / "Sanger_roster.csv.gz")
    wanted = {}
    for row in roster.loc[~roster.anchor].itertuples():
        k = key(row.MASTER_CELL_ID, row.first, row.second, row.a1, row.b1)
        wanted.setdefault(k, []).append((row.id, row.experiment, row.plate))
    selected = []
    for name, well in sanger_tables(
        matrix / "sanger_metadata/matrix_well_stats_GDSC_007_010_plus_Spiper1.zip"
    ):
        gated = (
            roster[roster.source.eq(name)][[*NEIGHBORS, "center_row"]]
            .to_numpy()
            .ravel()
        )
        eligible = well[
            ~well.record.isin(gated) & well.MASTER_CELL_ID.isin({k[0] for k in wanted})
        ]
        cols = [*SKEY, "lib1_conc", "lib2_conc", "POSITION", "record"]
        for project, barcode, line, block, a, b, ca, cb, pos, number in eligible[
            cols
        ].itertuples(index=False, name=None):
            k = key(line, lookup[a], lookup[b], ca, cb)
            if k not in wanted:
                continue
            plate = f"{project}/{barcode}"
            for ident, original_project, original_plate in wanted[k]:
                if plate == original_plate:
                    continue
                raw_key = f"{project}/{barcode}/{pos}/{line}/{block}"
                selected.append(
                    {
                        "id": ident,
                        "source": name,
                        "record": number,
                        "repeat_plate": plate,
                        "same_project": project == original_project,
                        "priority": hashlib.sha256(
                            ("f15-repeat/" + raw_key).encode()
                        ).hexdigest(),
                    }
                )
    out = pd.DataFrame.from_records(selected)
    if out.empty:
        raise ValueError("No matching external physical wells")
    out.sort_values(
        ["id", "same_project", "priority"], ascending=[True, False, True]
    ).to_csv(viability / "repeat_metadata.csv.gz", index=False)
    result = {}
    for label, v in (("same_project", out[out.same_project]), ("all_projects", out)):
        matched = roster[roster.id.isin(v.id)]
        result[label] = {
            "held_matrices": len(matched),
            "pairs": matched.pair.nunique(),
            "lines": matched.line.nunique(),
            "additional_wells": len(v.drop_duplicates(["source", "record"])),
            "additional_plates": v.repeat_plate.nunique(),
        }
    return {
        "site": "Sanger",
        "held_total": int((~roster.anchor).sum()),
        "matched": result,
        "response_numeric_fields_read": 0,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("viability", type=Path)
    o = cli.parse_args()
    (o.viability / "repeat_registry.json").write_text(
        json.dumps(match(o.matrix, o.viability), indent=2) + "\n"
    )
