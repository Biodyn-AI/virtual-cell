"""Count Sanger acquisition-supported dose grids without loading any measured outcome."""

import argparse
import json
import zipfile
from pathlib import Path
import pandas as pd

FIELDS = [
    "PROJECT_NAME",
    "BARCODE",
    "MASTER_CELL_ID",
    "POSITION",
    "lib1_drug_id",
    "lib2_drug_id",
    "lib1_conc",
    "lib2_conc",
    "cmatrix",
    "treatment",
]
GROUP = [
    "PROJECT_NAME",
    "BARCODE",
    "MASTER_CELL_ID",
    "cmatrix",
    "lib1_drug_id",
    "lib2_drug_id",
]


def count(archive):
    eligible = []
    summaries = {}
    with zipfile.ZipFile(archive) as source:
        for name in sorted(v for v in source.namelist() if v.lower().endswith(".csv")):
            with source.open(name) as blob:
                raw = pd.read_csv(blob, usecols=FIELDS)
            rows = raw[
                raw.treatment.eq("C") & raw.lib1_conc.gt(0) & raw.lib2_conc.gt(0)
            ]
            unique = rows.drop_duplicates(GROUP + ["lib1_conc", "lib2_conc"])
            table = unique.groupby(GROUP, observed=True).agg(
                a=("lib1_conc", "nunique"),
                b=("lib2_conc", "nunique"),
                dose_pairs=("POSITION", "size"),
                coords=("POSITION", "nunique"),
            )
            physical = rows.groupby(GROUP, observed=True).size()
            # One physical well per unique dose pair; all concentrations crossed.
            good = table[
                (physical == table.dose_pairs)
                & (table.coords == table.dose_pairs)
                & (table.dose_pairs == table.a * table.b)
                & (table.a >= 3)
                & (table.b >= 3)
            ].reset_index()
            summaries[name] = {
                "raw_rows": len(raw),
                "complete_unique_rectangles": len(good),
                "of_which_7_by_7": int((good.a.eq(7) & good.b.eq(7)).sum()),
                "physical_barcodes": good.BARCODE.nunique(),
            }
            eligible.append(good)
    all_rows = pd.concat(eligible)
    pairs = [
        tuple(sorted((a, b)))
        for a, b in all_rows[["lib1_drug_id", "lib2_drug_id"]].itertuples(
            index=False, name=None
        )
    ]
    return dict(
        projects=summaries,
        total_complete=len(all_rows),
        unique_pairs=len(set(pairs)),
        unique_cell_models=all_rows.MASTER_CELL_ID.nunique(),
        distinct_project_barcode=all_rows[["PROJECT_NAME", "BARCODE"]]
        .drop_duplicates()
        .shape[0],
        columns=FIELDS,
        source_url="https://doi.org/10.6084/m9.figshare.25266697.v2",
        source_paper="https://pmc.ncbi.nlm.nih.gov/articles/PMC11061612/",
        held_measurements_read=0,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(count(args.archive), indent=2) + "\n")
