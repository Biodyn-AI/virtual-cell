"""Join exact common chemicals and patient families before opening the two labs' central doses."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import numpy as np
import pandas as pd
from repeat_drug_data import hash_number, write_json

SITES = ("FIMM", "GRAY")


def five_indices(doses):
    x = np.asarray(doses, float)
    ix = np.flatnonzero(np.isfinite(x) & (x > 0))
    _, first = np.unique(x[ix], return_index=True)
    order = ix[first]
    if len(order) < 5:
        return None
    return order[np.rint(np.linspace(0, len(order) - 1, 5)).astype(int)]


def canonical(txt):
    return re.sub(r"[^A-Z0-9]", "", str(txt).upper())


def donor_map(reg, cells):
    rr = defaultdict(set)
    cos = defaultdict(set)
    names = defaultdict(set)
    for m in reg.itertuples():
        if m.PatientID and m.ModelType == "Cell Line":
            for key, source in ((rr, m.RRID), (cos, m.COSMICID)):
                if source:
                    key[str(source).replace("RRID:", "").strip()].add(m.PatientID)
            for name in (
                m.StrippedCellLineName,
                m.CellLineName,
                m.CCLEName.split("_")[0],
            ):
                if name:
                    names[canonical(name)].add(m.PatientID)
    result = {}
    for _, cell in cells.iterrows():
        c = cell.cellid
        if pd.isna(c):
            continue
        from_id = set()
        for key, field in ((rr, "Cellosaurus.Accession.id"), (cos, "Cosmic ID")):
            if pd.notna(cell.get(field)):
                from_id |= key.get(str(cell[field]), set())
        from_name = names.get(canonical(c), set())
        if len(from_id) == 1 and (not from_name or from_id == from_name):
            result[c] = next(iter(from_id))
        elif not from_id and len(from_name) == 1:
            result[c] = next(iter(from_name))
    return result


def metadata(root, folder):
    meta = pd.read_csv(
        root / "source-archives/organoid-fitness-published/depmap24q4/Model.csv",
        dtype=str,
        keep_default_na=False,
    )
    mapping = {}
    records = {}
    for site in SITES:
        src = folder / "source"
        cells = pd.read_csv(src / f"{site}_cells.tsv", sep="\t", dtype=str)
        donors = donor_map(meta, cells)
        drugs = pd.read_csv(src / f"{site}_drugs.tsv", sep="\t", dtype=str)
        drugs = drugs[
            drugs.inchikey.str.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", na=False)
        ]
        mapping[site] = (
            drugs.groupby("drugid")
            .inchikey.agg(lambda v: v.iloc[0] if v.nunique() == 1 else "")
            .to_dict()
        )
        df = pd.read_csv(src / f"{site}_concentrations.tsv", sep="\t")
        dose = df.iloc[:, 3:].to_numpy(float)
        result = []
        for i, row in df.iloc[:, :3].iterrows():
            family = donors.get(row.cell)
            key = mapping[site].get(row.drug)
            idx = five_indices(dose[i])
            if family and key and idx is not None:
                result.append(
                    (i, family, key, idx, tuple(np.round(np.log10(dose[i, idx]), 7)))
                )
        records[site] = result
    common = set(mapping["FIMM"].values()) & set(mapping["GRAY"].values())
    common.discard("")
    dual = {r[1] for r in records["FIMM"]} & {r[1] for r in records["GRAY"]}
    return records, common, dual


def assemble(root, folder):
    records, common, dual = metadata(root, folder)
    source = folder / "source"
    complete = []
    for site_idx, site in enumerate(SITES):
        # Apply the cohort assignment before selecting numeric response columns.
        values = pd.read_csv(source / f"{site}_viability.tsv", sep="\t", index_col=0)
        aggregate = defaultdict(list)
        for i, f, key, ix, t in records[site]:
            hist = hash_number("repeat-drug-dose-family-v1", f) % 100 < 55
            if not hist and (
                key not in common
                or (
                    f in dual
                    and hash_number("repeat-drug-dose-site-v1", f) % 2 != site_idx
                )
            ):
                continue
            probes = values.iloc[i, ix[[0, 1, 3, 4]]].to_numpy(float) / 100
            if not np.isfinite(probes).all():
                continue
            y = float(values.iloc[i, ix[2]]) / 100 if hist else np.nan
            if hist and not np.isfinite(y):
                continue
            aggregate[f, key, t, hist].append((i, int(ix[2]), probes, y))
        for (f, key, t, hist), a in aggregate.items():
            probe = np.mean([p[2] for p in a], axis=0)
            target = float(np.mean([p[3] for p in a])) if hist else np.nan
            complete.append(
                (site, f, key, t, hist, probe, target, [(p[0], p[1]) for p in a])
            )
    sites = np.array([r[0] for r in complete])
    groups = np.array([r[1] for r in complete])
    drugs = np.array([r[2] for r in complete])
    train = np.array([r[4] for r in complete])
    primary = sorted(
        set.intersection(*[set(drugs[(sites == s) & ~train]) for s in SITES])
    )
    keep = train | np.isin(drugs, primary)
    complete = [r for r, save in zip(complete, keep) if save]
    sites, groups, drugs, train = sites[keep], groups[keep], drugs[keep], train[keep]
    loc = np.array([r[3] for r in complete])
    obs = np.array([r[5] for r in complete])
    y = np.array([r[6] for r in complete])
    if set(groups[train]) & set(groups[~train]) or set(
        groups[~train & (sites == "FIMM")]
    ) & set(groups[~train & (sites == "GRAY")]):
        raise ValueError("Patient partition conflict")
    np.savez_compressed(
        folder / "inputs.npz",
        site=sites,
        family=groups,
        drug=drugs,
        training=train,
        concentrations_log10=loc,
        neighbors=obs,
        target_train=y,
    )
    write_json(
        folder / "truth_roster.json",
        [
            dict(site=r[0], family=r[1], drug=r[2], raw=r[7])
            for r in complete
            if not r[4]
        ],
    )
    report = {
        s: dict(
            train_families=len(np.unique(groups[train & (sites == s)])),
            test_families=len(np.unique(groups[~train & (sites == s)])),
            train_curves=int((train & (sites == s)).sum()),
            test_curves=int((~train & (sites == s)).sum()),
            evaluated_drugs=primary,
        )
        for s in SITES
    }
    write_json(folder / "cohort.json", report)
    print(
        {
            s: {k: v for k, v in d.items() if k != "evaluated_drugs"}
            | {"common_drugs": len(primary)}
            for s, d in report.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    assemble(a.root, a.folder)
