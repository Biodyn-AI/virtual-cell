"""Count and match prospective U2OS physical assays using only public plate and chemistry metadata."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_painting_data import role


def audit(root):
    folder = root / "next_u2os_metadata"
    chemicals = pd.read_csv(
        root / "euopenscreen/jump_chemical_parents.csv.gz",
        dtype=str,
        keep_default_na=False,
    )
    chemicals = chemicals[chemicals.parent.ne("")].copy()
    chemicals["connectivity"] = chemicals.parent.str.split("-").str[0]
    plates = pd.read_csv(root / "source/plate.csv.gz", dtype=str)
    wells = pd.read_csv(root / "source/well.csv.gz", dtype=str)
    vehicle = "JCP2022_033924"
    donor = 2
    hist = set(
        pd.read_csv(root / "scaffold/mapping.csv.gz", dtype=str).connectivity.dropna()
    )
    prior_plates = set()
    for case in (
        "production",
        "nuclear",
        "confirmation_a",
        "confirmation_b",
        "confirmation_c",
        "confirmation_d",
    ):
        reg = json.loads((root / case / "registry.json").read_text())
        hist.update(chemicals.loc[chemicals.id.isin(reg["compounds"]), "connectivity"])
        prior_plates.update(
            row["Metadata_Plate"]
            for row in reg["plates"]
            if row["Metadata_Source"] == "source_2"
        )
    ref = wells.merge(
        plates[["Metadata_Source", "Metadata_Plate", "Metadata_PlateType"]],
        validate="many_to_one",
    )
    target_ids = set(ref.loc[ref.Metadata_PlateType.eq("TARGET2"), "Metadata_JCP2022"])
    hist.update(chemicals.loc[chemicals.id.isin(target_ids), "connectivity"])
    roster = ref[
        ref.Metadata_Source.eq("source_2") & ref.Metadata_PlateType.eq("COMPOUND")
    ].copy()
    joined = roster.merge(
        chemicals[["id", "parent", "connectivity"]],
        left_on="Metadata_JCP2022",
        right_on="id",
    )
    joined = joined[~joined.connectivity.isin(hist)]
    donor_parents = set(joined.parent)
    clean_donor = set(joined.loc[~joined.Metadata_Plate.isin(prior_plates), "parent"])
    fmp = pd.read_csv(root / "euopenscreen/chemistry.csv.gz", dtype=str)
    fmp_keys = set(fmp.parent_key) & donor_parents
    broad_source = pd.read_csv(folder / "wawer_curated_metadata.csv.gz", dtype=str)
    broad_source["dose"] = pd.to_numeric(
        broad_source.Metadata_pert_dose_micromolar, errors="coerce"
    )
    broad_source = broad_source[
        broad_source.Metadata_pert_timepoint.eq("48")
        & broad_source.Metadata_cell_id.eq("U2OS")
    ]
    compounds = pd.read_csv(folder / "wawer_chemistry.csv.gz", dtype=str)
    mixed = broad_source.merge(
        compounds,
        left_on="Metadata_pert_id",
        right_on="broad_sample",
        validate="many_to_one",
    )
    mixed = mixed[mixed.parent.isin(donor_parents)]
    broad = mixed[mixed.dose.eq(10.0)]
    broad_keys = set(broad.parent)
    all_keys = sorted(fmp_keys | broad_keys)
    ids = pd.DataFrame({"parent": all_keys})
    ids["connectivity"] = ids.parent.str.split("-").str[0]
    ids["anchor"] = ids.connectivity.map(lambda c: role("cross-study-u2os/" + c))
    ids["has_unused_donor_plate"] = ids.parent.isin(clean_donor)
    ids["fmp"] = ids.parent.isin(fmp_keys)
    ids["broad"] = ids.parent.isin(broad_keys)
    ids.to_csv(folder / "roster.csv.gz", index=False)
    selected = joined[joined.parent.isin(all_keys)].copy()
    selected.to_csv(folder / "selected_donor_wells.csv.gz", index=False)
    broad.to_csv(folder / "selected_broad_wells.csv.gz", index=False)
    fmp[fmp.parent_key.isin(fmp_keys)].to_csv(
        folder / "selected_fmp_treatments.csv.gz", index=False
    )

    def plate_counts(table):
        rates = table.groupby("parent").Metadata_Plate.nunique()
        return dict(
            physical=table.Metadata_Plate.nunique(),
            repeats_min=int(rates.min()),
            repeats_max=int(rates.max()),
            repeats_median=float(rates.median()),
        )

    sub = roster[roster.Metadata_Plate.isin(selected.Metadata_Plate)]
    jctrl = sub[sub.Metadata_JCP2022.eq(vehicle)].groupby("Metadata_Plate").size()
    control = broad_source[
        broad_source.Metadata_pert_type.eq("control")
        & broad_source.Metadata_Plate.isin(broad.Metadata_Plate)
    ]
    assert set(control.Metadata_pert_id) == {"DMSO"}
    ctr = control.groupby("Metadata_Plate").size()

    def counts(mask):
        v = ids[mask]
        return dict(
            all=len(v), anchors=int(v.anchor.sum()), held=int((~v.anchor).sum())
        )

    result = dict(
        donor=donor,
        prior_controls_and_all_confirmation_d_chemistry_excluded=True,
        historical_donor_plate_barcodes=len(prior_plates),
        restricted_donor_fmp=counts(ids.fmp & ids.has_unused_donor_plate),
        restricted_donor_broad=counts(ids.broad & ids.has_unused_donor_plate),
        restricted_donor_shared=counts(
            ids.fmp & ids.broad & ids.has_unused_donor_plate
        ),
        prior_jcp_connectivities_excluded=len(hist),
        fmp=counts(ids.fmp),
        broad=counts(ids.broad),
        shared=counts(ids.fmp & ids.broad),
        union=counts(np.ones(len(ids), bool)),
        broad_all_doses=len(set(mixed.parent)),
        broad_within_1_percent=len(set(mixed[mixed.dose.between(9.9, 10.1)].parent)),
        broad_design=plate_counts(broad),
        donor_design=plate_counts(selected),
        donor_controls=[int(jctrl.min()), float(jctrl.median()), int(jctrl.max())],
        broad_controls=[int(ctr.min()), float(ctr.median()), int(ctr.max())],
    )
    (folder / "qualified_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
