"""Count untouched NCI drug pairs and physical plates using only dose design metadata."""

import argparse
import json
from pathlib import Path

import pandas as pd
from repeat_matrix_data import KEY, NCI_FIELDS, matrices


def count(root, roster_destination=None):
    nci = ("1A", "FF", "FG")
    old_pairs = set()
    old_plates = set()
    for site in nci:
        roster = pd.read_csv(root / f"{site}_roster.csv.gz", dtype=str)
        old_pairs.update(roster.pair)
        for exp, labels in roster[["experiment", "plate"]].itertuples(
            index=False, name=None
        ):
            old_plates.update((site, exp, v) for v in labels.split("|"))
    chunks = {"FF": [], "FG": []}
    for raw in pd.read_csv(
        root / "source/ComboDrugGrowth_Nov2017.zip",
        usecols=[*NCI_FIELDS, "VALID"],
        dtype={k: "str" for k in NCI_FIELDS if k not in ("CONC1", "CONC2")},
        chunksize=100000,
    ):
        rows = raw[
            raw.SCREENER.isin(chunks) & raw.NSC2.notna() & raw.VALID.eq("Y")
        ].rename(columns=NCI_FIELDS)
        if rows.empty:
            continue
        pair = pd.Series(
            ["/".join(sorted((a, b))) for a, b in zip(rows["first"], rows["second"])],
            index=rows.index,
        )
        fresh = ~pair.isin(old_pairs)
        rows = rows[fresh].copy()
        rows["known_physical"] = [
            k in old_plates
            for k in rows[["site", "experiment", "plate"]].itertuples(
                index=False, name=None
            )
        ]
        rows["record"] = rows.index
        for site, g in rows.groupby("site"):
            chunks[site].append(g[[*KEY, "a", "b", "record", "known_physical"]])
    summary = {}
    eligible = {}
    for site, parts in chunks.items():
        f = (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=[*KEY, "a", "b", "record", "known_physical"])
        )
        both = f[~f["known_physical"]]
        for label, frame in [("new_pair", f), ("new_pair_and_plate", both)]:
            z = matrices(frame) if len(frame) else frame
            if len(z):
                ids = [
                    "/".join(sorted((a, b))) for a, b in zip(z["first"], z["second"])
                ]
                pairs = set(ids)
                summary[f"{site}/{label}"] = {
                    "physical_matrices": len(z),
                    "unique_pairs": len(pairs),
                    "cell_lines": z.line.nunique(),
                    "experiments": z.experiment.nunique(),
                    "plate_groups": z[["experiment", "plate"]]
                    .drop_duplicates()
                    .shape[0],
                }
            else:
                pairs = set()
                summary[f"{site}/{label}"] = {
                    "physical_matrices": 0,
                    "unique_pairs": 0,
                    "cell_lines": 0,
                    "experiments": 0,
                    "plate_groups": 0,
                }
            if label == "new_pair_and_plate":
                eligible[site] = pairs
                if roster_destination is not None and len(z):
                    from repeat_matrix_data import digest

                    z = z.assign(
                        pair=ids,
                        anchor=False,
                        id=[
                            digest(
                                "matrix-physical-v1/"
                                + json.dumps(list(k), ensure_ascii=True)
                            )
                            for k in z[KEY].itertuples(index=False, name=None)
                        ],
                    ).sort_values("id")
                    if z.id.duplicated().any():
                        raise ValueError("Duplicate physical matrix in fresh roster")
                    z.to_csv(roster_destination / f"{site}_roster.csv.gz", index=False)
    return {
        "sixth_family_assayed_nci_pairs": len(old_pairs),
        "sixth_family_assayed_nci_physical_labels": len(old_plates),
        "new_eligible": summary,
        "shared_eligible_pairs_across_ff_fg": len(eligible["FF"] & eligible["FG"]),
        "source_fields_read": [*NCI_FIELDS, "VALID"],
        "all_roles_and_outcomes_unopened": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(count(args.matrix), indent=2) + "\n")
