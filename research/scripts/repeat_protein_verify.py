"""Re-read both receiving laboratories and check every forecast's primary error."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from repeat_protein_data import sources
from repeat_protein_score import NOMINEE


def read_held(prior, panel, identifiers, targets):
    if panel == "Shi":
        s = pd.read_excel(
            prior / "eligibility/shi_proteins.xlsx", sheet_name="Total proteins"
        )
        name = s.columns[0]
        s = s.drop_duplicates(name, keep=False).set_index(name).reindex(targets)
        arrays = []
        for label in identifiers:
            vals = s[[k for k in s if k.rsplit("_", 1)[0] == label]].to_numpy(
                dtype=float
            )
            for column in vals.T:
                observed = column[np.isfinite(column)]
                if len(observed):
                    low = np.min(observed)
                    if sum(column == low) >= max(3, 0.01 * len(targets)):
                        column[column == low] = np.nan
            with np.errstate(divide="ignore", invalid="ignore"):
                arrays.append(
                    np.nanmedian(np.log2(np.where(vals > 0, vals, np.nan)), axis=1)
                )
        return np.array(arrays)
    book = prior / "source/frejno_proteins.xlsx"
    annot = pd.read_excel(
        book,
        sheet_name="Annotation " + panel + " Trypsin",
        usecols=["ID", "Majority protein IDs"],
    )
    map_ = (
        annot.dropna()
        .drop_duplicates("Majority protein IDs", keep=False)
        .set_index("ID")["Majority protein IDs"]
    )
    vals = pd.read_excel(book, sheet_name=panel + " Trypsin")
    # Keep encounter records with any actual reported measurement anywhere on the plate.
    idx = vals.columns[0]
    vals = vals.dropna(subset=vals.columns[1:], how="all").drop_duplicates(
        idx, keep=False
    )
    vals = vals[vals[idx].isin(map_.index)].copy()
    vals.index = vals[idx].map(map_)
    return vals.reindex(targets)[identifiers].to_numpy(dtype=float).T


def gold(volume, folder):
    _, prior, _ = sources(volume)
    earlier = np.union1d(
        np.load(prior / "tmt/inputs.npz")["target"],
        np.load(prior / "rppa/inputs.npz")["target"],
    )
    audit = {}
    for lane in ("partners", "atlas"):
        base = folder if lane == "partners" else folder / "atlas"
        outcomes = json.loads((base / "scores.json").read_text())
        rec = pd.read_csv(base / "cohort.tsv", sep="\t")
        predictions = dict(
            np.load(
                base
                / ("forecasts.npz" if lane == "partners" else "eligible_forecasts.npz")
            )
        )
        if lane == "partners":
            predictions.update(dict(np.load(base / "mofa.npz")))
        if rec.family.duplicated().any():
            raise ValueError("Receiving family repeated")
        current = np.load(
            (folder / "ProCan.npz") if lane == "partners" else (base / "source.npz")
        )
        heldouts = set(rec.family)
        if lane == "partners":
            others = np.load(base / "CCLE.npz")
            if set(current["family"]) & set(others["family"]):
                raise ValueError("Source cohorts overlap")
            if heldouts & (set(current["family"]) | set(others["family"])):
                raise ValueError("Receiving family entered fit")
        elif heldouts & set(current["families"]):
            raise ValueError("Receiving family entered atlas fit")
        for panel in ("NCI60", "CRC65", "Shi"):
            a = np.load(base / (panel + ".npz"))
            h = np.load(base / (panel + "_held.npz"))
            targets = a["targets"] if lane == "partners" else a["target"]
            old = (
                earlier
                if lane == "partners"
                else np.union1d(earlier, np.load(folder / "ProCan.npz")["targets"])
            )
            if set(targets) & (set(old) | set(a["pilot"])):
                raise ValueError("Old targets or pilots leaked into primary task")
            data = read_held(
                prior,
                panel,
                rec.loc[(rec.panel == panel) & ~rec.cal, "label"].to_list(),
                targets,
            )
            np.testing.assert_allclose(
                data, h["truth"], atol=1e-8, rtol=0, equal_nan=True
            )
            if lane == "partners":
                use = (np.isfinite(a["y"]).sum(0) >= 6) & a["links"].any(0)
                mask = np.isfinite(data) & use
                scales = h["scale"]
                expected = outcomes["sites"][panel]["physical_partners"]["mae"]
            else:
                mask = np.isfinite(data) & h["valid"][None] & h["available"]
                scales = h["sd"]
                expected = outcomes["sites"][panel]["primary"]["mae"]
            deviations = []
            for name, est in expected.items():
                absolute = np.abs(predictions[panel + "__" + name] - data) / scales
                unit_losses = [
                    loss[m].mean() for loss, m in zip(absolute, mask) if m.any()
                ]
                deviations.append(abs(np.mean(unit_losses) - est))
            if max(deviations) > 1e-6:
                raise ValueError((lane, panel, max(deviations)))
            audit[lane + "/" + panel] = dict(
                n=len(data),
                methods=len(expected),
                observations=int(mask.sum()),
                max_mae_delta=float(max(deviations)),
            )
    (folder / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


def comparator_intervals(folder):
    receipt = json.loads((folder / "scores.json").read_text())
    allp = dict(np.load(folder / "forecasts.npz"))
    allp.update(dict(np.load(folder / "mofa.npz")))
    methods = sorted(receipt["sites"]["Shi"]["physical_partners"]["mae"])
    official = [i for i, k in enumerate(methods) if k.startswith("mofa_")]
    outputs = {}
    bootstrap = {}
    # Shared accession resampling couples the two cohorts from the Frejno experiment.
    nr = 3000
    base = np.load(folder / "Shi.npz")
    idx = np.flatnonzero(base["links"].any(0))
    counts = (
        np.random.default_rng(8155)
        .multinomial(len(idx), np.ones(len(idx)) / len(idx), size=nr)
        .T
    )
    for panel in ("Shi", "NCI60", "CRC65"):
        a = np.load(folder / (panel + ".npz"))
        yy = np.load(folder / (panel + "_held.npz"))
        truth = yy["truth"][:, idx]
        use = np.isfinite(a["y"][:, idx]).sum(0) >= 6
        mask = np.isfinite(truth) & use[None]
        n = len(truth)
        sample = np.random.default_rng(2705 + n).integers(n, size=(nr, n))
        w = mask @ counts
        good = w > 0
        all_boot = []
        two = []
        for k in methods:
            raw = np.abs(allp[panel + "__" + k][:, idx] - truth) / yy["scale"][idx]
            dev = np.where(mask, raw, 0)
            x = dev.sum(1) / mask.sum(1)
            all_boot.append(x[sample].mean(1))
            table = np.divide(
                dev @ counts, w, out=np.zeros_like(w, dtype=float), where=good
            )
            pick = table[sample, np.arange(nr)[:, None]]
            valid = good[sample, np.arange(nr)[:, None]]
            two.append(
                np.divide(
                    pick.sum(1), valid.sum(1), out=np.zeros(nr), where=valid.sum(1) > 0
                )
            )
        bootstrap[panel] = [np.array(all_boot), np.array(two)]
    bootstrap["Frejno_equal_panels"] = [
        (x + y) / 2 for x, y in zip(bootstrap["NCI60"], bootstrap["CRC65"])
    ]
    for name, mats in bootstrap.items():
        m = receipt["sites"][name]["physical_partners"]["mae"]
        active = methods.index(NOMINEE)
        group = {}
        for label, idxs in [
            ("official_mofa", official),
            ("gene_permuted", [methods.index("shuffled_ensemble")]),
            ("all", [i for i in range(len(methods)) if i != active]),
        ]:
            group[label] = dict(
                gain=float(min(m[methods[i]] for i in idxs) - m[NOMINEE]),
                donor_ci=np.quantile(
                    mats[0][idxs].min(0) - mats[0][active], [0.025, 0.975]
                ).tolist(),
                donor_target_ci=np.quantile(
                    mats[1][idxs].min(0) - mats[1][active], [0.025, 0.975]
                ).tolist(),
            )
        outputs[name] = group
    (folder / "paired_target_intervals.json").write_text(
        json.dumps(outputs, indent=2) + "\n"
    )
    print({k: v["official_mofa"] for k, v in outputs.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["verify", "intervals"])
    p.add_argument("volume", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    if a.stage == "verify":
        gold(a.volume, a.folder)
    else:
        comparator_intervals(a.folder)
