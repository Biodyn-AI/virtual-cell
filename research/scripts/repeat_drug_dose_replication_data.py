"""Recover measured-dose response from two original, independent drug-screen releases."""

import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from repeat_drug_data import hash_number, write_json
from repeat_drug_dose_data import five_indices, donor_map

SITES = ("CTRPv2", "GDSC2")


def keys_by_id(mapping, field, keycol, roster):
    # Source databases sometimes assign several screen IDs to one exact structure.
    rows = mapping[[field, keycol]].dropna().copy()
    rows[field] = rows[field].str.split(";")
    rows = rows.explode(field)
    groups = rows.groupby(field)[keycol].agg(set)
    return {
        int(i): next(iter(keys))
        for i, keys in groups.items()
        if str(i).isdigit() and len(keys) == 1 and keys.issubset(roster)
    }


def normalize_plate(row, chemicals):
    tags = row.TAG
    dmso = row.loc[tags.eq("NC-1"), "INTENSITY"].dropna()
    blank = row.loc[tags.eq("B"), "INTENSITY"].dropna()
    treated = row.loc[
        row.DRUG_ID.isin(chemicals) & tags.str.fullmatch(r"L\d+-D\d+-S", na=False)
    ].copy()
    if min(len(dmso), len(blank)) < 3 or dmso.median() <= blank.median():
        return pd.DataFrame()
    treated["viability"] = (treated.INTENSITY - blank.median()) / (
        dmso.median() - blank.median()
    )
    return treated


def export(root, folder, site, expansion=False):
    previous = folder.parent / "dose"
    mapped = root / "analyses/2026-12-05-multitask-drug"
    drugs = pd.read_csv(mapped / "source/drug-name-map.csv", dtype=str)
    reg = pd.read_csv(
        root / "source-archives/organoid-fitness-published/depmap24q4/Model.csv",
        dtype=str,
        keep_default_na=False,
    )
    roster = set(
        json.loads((previous / "cohort.json").read_text())["FIMM"]["evaluated_drugs"]
    )
    if expansion:
        # Only the list of marketed screen identifiers is read from the GDSC2 summaries.
        ids = set(
            pd.read_csv(mapped / "source/gdsc2.csv.gz", usecols=["DRUG_ID"]).DRUG_ID
        )
        available = set(drugs.gdsc_inchikey.dropna()) & set(
            drugs.ctrp2_inchikey.dropna()
        )
        g = keys_by_id(drugs, "gdsc_drugid", "gdsc_inchikey", available)
        c = keys_by_id(drugs, "ctrp2_master_cpd_id", "ctrp2_inchikey", available)
        fresh = ({key for i, key in g.items() if i in ids} & set(c.values())) - roster
        roster = set(
            sorted(
                fresh, key=lambda k: hash_number("repeat-drug-compound-expansion", k)
            )[:36]
        )
    chunks = []
    if site == SITES[0]:
        chemicals = keys_by_id(drugs, "ctrp2_master_cpd_id", "ctrp2_inchikey", roster)
        with zipfile.ZipFile(mapped / "replication/source/ctrp20.zip") as arc:
            cells = pd.read_csv(arc.open("v20.meta.per_cell_line.txt"), sep="\t")
            cells["cellid"] = cells.ccl_name
            families = donor_map(reg, cells)
            cells["family"] = cells.cellid.map(families)
            ex = pd.read_csv(arc.open("v20.meta.per_experiment.txt"), sep="\t")
            ex = (
                ex[ex.snp_fp_status.eq("SNP-matched-reference")]
                .merge(cells[["master_ccl_id", "family"]])
                .dropna(subset=["family"])
            )
            families_by_experiment = ex.groupby("experiment_id").family.agg(set)
            byex = families_by_experiment[families_by_experiment.map(len).eq(1)].map(
                lambda v: next(iter(v))
            )
            for raw in pd.read_csv(
                arc.open("v20.data.per_cpd_well.txt"),
                sep="\t",
                usecols=[
                    "master_cpd_id",
                    "cpd_conc_umol",
                    "experiment_id",
                    "bsub_value_log2",
                ],
                chunksize=250000,
            ):
                z = raw[
                    raw.master_cpd_id.isin(chemicals)
                    & raw.experiment_id.isin(byex.index)
                ]
                chunks.append(
                    pd.DataFrame(
                        {
                            "family": z.experiment_id.map(byex),
                            "drug": z.master_cpd_id.map(chemicals),
                            "dose": z.cpd_conc_umol,
                            "viability": np.exp2(z.bsub_value_log2),
                        }
                    )
                )
    else:
        chemicals = keys_by_id(drugs, "gdsc_drugid", "gdsc_inchikey", roster)
        file = previous / "source/GDSC2_public_raw_data_25Feb20.csv.gz"
        cols = [
            "BARCODE",
            "COSMIC_ID",
            "CELL_LINE_NAME",
            "TAG",
            "DRUG_ID",
            "CONC",
            "INTENSITY",
            "ASSAY",
            "DURATION",
        ]
        # A temporary boundary plate must stay intact for its control medians.
        tail = pd.DataFrame()
        seen = set()

        def add(grouped):
            for barcode, part in grouped.groupby("BARCODE", sort=False):
                if barcode in seen:
                    raise ValueError(f"Raw file is not plate-contiguous at {barcode}")
                seen.add(barcode)
                if not part.DRUG_ID.isin(chemicals).any():
                    continue
                z = normalize_plate(part, chemicals)
                if not z.empty:
                    chunks.append(
                        z[
                            [
                                "CELL_LINE_NAME",
                                "COSMIC_ID",
                                "DRUG_ID",
                                "CONC",
                                "viability",
                            ]
                        ]
                    )

        for raw in pd.read_csv(file, usecols=cols, chunksize=250000):
            raw = pd.concat(
                [tail, raw[raw.ASSAY.eq("Glo") & raw.DURATION.eq(4)]], ignore_index=True
            )
            last = raw.BARCODE.iloc[-1]
            tail = raw[raw.BARCODE.eq(last)]
            add(raw[raw.BARCODE.ne(last)])
        add(tail)
        raw = pd.concat(chunks, ignore_index=True)
        cells = (
            raw[["CELL_LINE_NAME", "COSMIC_ID"]]
            .drop_duplicates()
            .rename(columns={"CELL_LINE_NAME": "cellid", "COSMIC_ID": "Cosmic ID"})
        )
        cells["Cosmic ID"] = cells["Cosmic ID"].astype("Int64").astype("string")
        # A name reused for conflicting COSMIC IDs cannot identify one donor.
        cells = cells[~cells.cellid.duplicated(keep=False)]
        fam = donor_map(reg, cells)
        chunks = [
            pd.DataFrame(
                {
                    "family": raw.CELL_LINE_NAME.map(fam),
                    "drug": raw.DRUG_ID.map(chemicals),
                    "dose": raw.CONC,
                    "viability": raw.viability,
                }
            )
        ]
    rows = (
        pd.concat(chunks, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
    )
    rows = rows[rows.dose.gt(0)]
    # Dilution arithmetic can write the same nominal micromolar dose a few ULPs apart.
    rows["dose"] = np.char.mod("%.6g", rows.dose.to_numpy()).astype(float)
    rows.groupby(["family", "drug", "dose"]).viability.mean().to_csv(
        folder / f"{site}_measured.csv.gz", compression="gzip"
    )


def assemble(folder, expansion=False):
    with np.load(folder.parent / "dose/inputs.npz") as old:
        used = set(old["family"])
    raw = {s: pd.read_csv(folder / f"{s}_measured.csv.gz") for s in SITES}
    historical = {}
    if expansion:
        with np.load(folder.parent / "dose_replication/inputs.npz") as prev:
            used.update(prev["family"])
            historical = {
                s: set(prev["family"][(prev["site"] == s) & prev["training"]])
                for s in SITES
            }
    rosters = {s: set(x.family) - used for s, x in raw.items()}
    dual = set.intersection(*rosters.values())
    assignments = {}
    for i, site in enumerate(SITES):
        names = sorted(
            rosters[site], key=lambda f: hash_number("repeat-drug-raw-cap", f)
        )
        if expansion:
            hist = historical[site]
            held = set(
                f
                for f in names
                if f not in dual
                or hash_number("repeat-drug-expansion-site", f) % 2 == i
            )
            held = set(
                sorted(held, key=lambda f: hash_number("repeat-drug-expansion-cap", f))[
                    :200
                ]
            )
        else:
            hist = set(
                f for f in names if hash_number("repeat-drug-raw-train", f) % 100 < 65
            )
            eligible = [
                f
                for f in names
                if f not in hist
                and (f not in dual or hash_number("repeat-drug-raw-site", f) % 2 == i)
            ]
            hist = set([f for f in names if f in hist][:200])
            held = set(eligible[:120])
        assignments[site] = hist, held
    limits = (40, 25) if expansion else (20, 15)
    make_inputs(folder, raw, assignments, SITES, *limits)


def make_inputs(folder, raw, assignments, sites, min_train, min_test):
    cohorts = {}
    for site in sites:
        hist, held = assignments[site]
        eligible = hist | held
        cohorts[site] = []
        for (f, key), rows in raw[site].groupby(["family", "drug"]):
            if f not in eligible:
                continue
            doses = rows.dose.to_numpy()
            ix = five_indices(doses)
            if ix is None:
                continue
            status = f in hist
            cohorts[site].append(
                (
                    site,
                    f,
                    key,
                    status,
                    np.log10(doses[ix]),
                    rows.viability.to_numpy()[ix[[0, 1, 3, 4]]],
                    rows.viability.to_numpy()[ix[2]] if status else np.nan,
                    float(doses[ix[2]]),
                )
            )

    def covered(site):
        m = pd.DataFrame(
            [r[1:4] for r in cohorts[site]], columns=["family", "drug", "train"]
        )
        counts = m.groupby(["drug", "train"]).family.nunique().unstack(fill_value=0)
        return set(
            counts.index[(counts[True] >= min_train) & (counts[False] >= min_test)]
        )

    common = set.intersection(*[covered(s) for s in sites])
    if not common:
        raise ValueError("No common chemical qualifies")
    allrows = [r for s in sites for r in cohorts[s] if r[2] in common]
    site, fg, drug, train, concs, probes, target, center = zip(*allrows)
    train = np.array(train)
    assert not (set(np.array(fg)[train]) & set(np.array(fg)[~train]))
    assert not (
        set(np.array(fg)[~train & (np.array(site) == sites[0])])
        & set(np.array(fg)[~train & (np.array(site) == sites[1])])
    )
    np.savez_compressed(
        folder / "inputs.npz",
        site=site,
        family=fg,
        drug=drug,
        training=train,
        concentrations_log10=concs,
        neighbors=probes,
        target_train=target,
    )
    write_json(
        folder / "truth_roster.json",
        [
            {"site": s, "family": f, "drug": d, "center": c}
            for s, f, d, h, *_, c in allrows
            if not h
        ],
    )
    write_json(
        folder / "cohort.json",
        {
            s: {
                "families_train": len(set(np.array(fg)[train & (np.array(site) == s)])),
                "families_test": len(set(np.array(fg)[~train & (np.array(site) == s)])),
                "curves_train": int(sum(train & (np.array(site) == s))),
                "curves_test": int(sum(~train & (np.array(site) == s))),
                "drugs": sorted(common),
            }
            for s in sites
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=[*SITES, "assemble"])
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--expansion",
        action="store_true",
        help="Use the prespecified new-compound and new-family expansion",
    )
    a = p.parse_args()
    if a.stage == "assemble":
        assemble(a.folder, a.expansion)
    else:
        export(a.root, a.folder, a.stage, a.expansion)
