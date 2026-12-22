"""Audit source-frozen DTP rankings and equal-budget native-calibrated errors."""

import argparse
import io
import json
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from dependency_expression_nci import anchor, workbook, as_ids
from superiority_dependency_bridge import features, ridge
from superiority_dependency_bridge_study import digest
from superiority_drug_rank import rankings, jackknife_ranks
from superiority_drug_review import compare


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def primary_read(folder, ids, nsc):
    y = np.full((len(ids), len(nsc)), np.nan)
    w = workbook(folder)
    rows = iter(w["all"].values)
    for row in rows:
        if str(row[0]).startswith("NSC #"):
            break
    pos = [row.index(v) for v in ids]
    want = {s: i for i, s in enumerate(nsc)}
    seen = set()
    for row in rows:
        k = as_ids(row[0]) & set(want)
        if not k:
            continue
        s = k.pop()
        if s in seen:
            raise ValueError("Repeated NCI record")
        seen.add(s)
        y[:, want[s]] = [number(row[c]) for c in pos]
    w.close()
    return y


def independent_read(folder, ids, nsc):
    # Decode the physical XLSX XML independently, honoring shared strings and sparse cell addresses.
    with zipfile.ZipFile(folder / "source/DTP_NCI60_ZSCORE.zip") as archive:
        blob = archive.read("output/DTP_NCI60_ZSCORE.xlsx")
    tag = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(blob)) as xlsx:
        ss = ET.fromstring(xlsx.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in s.iter(tag + "t")) for s in ss]
        want = {str(s): j for j, s in enumerate(nsc)}
        y = np.full((len(ids), len(nsc)), np.nan)
        cells = {}
        with xlsx.open("xl/worksheets/sheet1.xml") as sheet:
            for _, elem in ET.iterparse(sheet, events=("end",)):
                if elem.tag != tag + "row":
                    continue
                num = int(elem.attrib["r"])
                row = {}
                if num >= 9:
                    for cell in elem:
                        key = re.match("[A-Z]+", cell.attrib["r"]).group(0)
                        v = cell.findtext(tag + "v")
                        row[key] = (
                            strings[int(v)]
                            if cell.get("t") == "s" and v is not None
                            else v
                        )
                    if num == 9:
                        cells = {
                            c: i
                            for i, label in enumerate(ids)
                            for c, v in row.items()
                            if v == label
                        }
                    else:
                        ns = str(row.get("A", "")).removesuffix(".0")
                        if ns in want:
                            for c, i in cells.items():
                                y[i, want[ns]] = number(row.get(c))
                elem.clear()
    return y


def loaded(folder):
    with np.load(folder / "inputs.npz") as z:
        f = dict(z)
    with np.load(folder / "source_forecasts.npz") as z:
        names = z["names"]
        bank = dict(zip(names, z["forecasts"]))
        patients = z["patients"]
        drugs = z["drugs"]
        ids = z["ids"]
        tissue = z["tissue"]
    for fn in ["literature_forecasts", "literature_scaled"]:
        with np.load(folder / (fn + ".npz")) as z:
            np.testing.assert_array_equal(patients, z["patients"])
            np.testing.assert_array_equal(drugs, z["drugs"])
            for k in z.files:
                if k.endswith(
                    ("authors", "historical_selection", "scaled", "scaled_calibrated")
                ):
                    bank["CaDRReS_" + k] = z[k]
    q = ~f["training"]
    np.testing.assert_array_equal(f["patients"][q], patients)
    np.testing.assert_array_equal(f["ids"][q], ids)
    lookup = {d: i for i, d in enumerate(drugs)}
    take = [lookup[d] for d in f["nci_drugs"]]
    # NCI activity increases with sensitivity, while the CTRP assay reports decreased curve area.
    bank = {k: -p[:, take].astype(float) for k, p in bank.items()}
    return f, bank, ids, tissue


def rank_contrast(bank, y, k, ref):
    a, da = jackknife_ranks(bank[k], y)
    b, db = jackknife_ranks(bank[ref], y)
    n = len(y)
    delta = da - db
    se = np.sqrt((n - 1) / n * np.square(delta - delta.mean()).sum())
    return dict(
        gain=float(a - b), ci95=[float(a - b - 1.96 * se), float(a - b + 1.96 * se)]
    )


def local_models(f, y, cal, test, cols):
    test_y = y[cal][:, cols]
    med = np.nanmedian(test_y, axis=0)
    out = {
        "local_median": np.broadcast_to(med, (len(test), len(med))).copy(),
        "zero": np.zeros((len(test), len(med))),
    }
    q = ~f["training"]
    t = f["tissue"][q]
    for k in ["expression", "x"]:
        x = f[k][q]
        xt, xq = features(x[cal], x[test])
        kk, cc = xt @ xt.T / xt.shape[1], xq @ xt.T / xt.shape[1]
        if k == "expression":
            r_gram, r_cross = kk, cc
        else:
            f_gram, f_cross = kk, cc
    same = np.equal.outer(t[cal], t[cal]).astype(float)
    cross = np.equal.outer(t[test], t[cal]).astype(float)
    for name, G, C in [
        ("rna", r_gram, r_cross),
        ("fitness", f_gram, f_cross),
        ("tissue", same, cross),
        ("multi", (r_gram + f_gram + same) / 3, (r_cross + f_cross + cross) / 3),
    ]:
        for alpha in [0.5, 2.0, 8.0]:
            out["local_" + name + "_ridge_" + str(alpha)] = ridge(G, C, test_y, alpha)
    x = np.c_[f["expression"][q], f["x"][q], np.equal.outer(t, np.unique(t[cal]))]
    xt, xq = features(x[cal], x[test])
    model = ExtraTreesRegressor(
        n_estimators=100,
        min_samples_leaf=2,
        max_features=0.6,
        random_state=837,
        n_jobs=1,
    )
    model.fit(xt, np.where(np.isfinite(test_y), test_y, med))
    out["local_trees"] = model.predict(xq)
    return out


def evaluate(folder):
    for k, v in json.loads((folder / "forecast_seal.json").read_text()).items():
        if digest(folder / k) != v:
            raise ValueError("Changed frozen file " + k)
    f, bank, ids, t = loaded(folder)
    nsc = f["nsc"]
    y = primary_read(folder, ids, nsc)
    independent = independent_read(folder, ids, nsc)
    np.testing.assert_allclose(y, independent, rtol=0, atol=2e-8, equal_nan=True)
    np.savez_compressed(
        folder / "held_activity.npz", ids=ids, drugs=f["nci_drugs"], nsc=nsc, activity=y
    )
    primary = rankings(bank, y, "coupled_expression")
    # Direct per-drug scipy recomputation validates the independent rank/jackknife implementation.
    rho = []
    for h, p in zip(y.T, bank["coupled_expression"].T):
        ok = np.isfinite(h)
        if ok.sum() >= 8 and np.ptp(h[ok]) > 0:
            rho.append(spearmanr(h[ok], p[ok]).statistic if np.ptp(p[ok]) > 0 else 0.0)
    np.testing.assert_allclose(np.mean(rho), primary["rank"], atol=1e-12)
    primary["comparisons"] = {
        k: rank_contrast(bank, y, "coupled_expression", k)
        for k in [
            "prior_coupled",
            "global",
            "sham_coupled",
            "no_target_rna_coupled",
            "unsigned_coupled",
        ]
    }
    cal = np.flatnonzero(f["cal"])
    test = np.flatnonzero(~f["cal"])
    cols = (np.isfinite(y[cal]).sum(0) >= 4) & (np.isfinite(y[test]).sum(0) >= 1)
    native = {
        k: anchor(pred[:, cols], y[cal][:, cols], cal, test) for k, pred in bank.items()
    }
    native.update(local_models(f, y, cal, test, cols))
    yy = y[test][:, cols]
    magnitude = compare(native, yy, t[test], "coupled_expression")
    native_sources = {k: v for k, v in native.items() if k in bank}
    magnitude["source_only"] = {
        k: v
        for k, v in compare(native_sources, yy, t[test], "coupled_expression").items()
        if k != "scores"
    }
    for nm in ["sham_coupled", "prior_coupled", "global", "no_target_rna_coupled"]:
        delta = np.nanmean(
            abs(native[nm] - yy) - abs(native["coupled_expression"] - yy), 1
        )
        draws = np.random.default_rng(625).integers(len(test), size=(5000, len(test)))
        magnitude.setdefault("prespecified_pairs", {})[nm] = dict(
            gain=float(delta.mean()),
            ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
        )
    out = dict(
        cohort=json.loads((folder / "cohort.json").read_text()),
        observations=int(np.isfinite(y).sum()),
        rank_targets=len(rho),
        methods=len(bank),
        rank=primary,
        magnitude=magnitude,
        independent_raw_max_abs=float(np.nanmax(abs(y - independent))),
        direct_scipy_rank=float(np.mean(rho)),
    )
    (folder / "scores.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Rank",
        primary["rank"],
        primary["best"],
        primary["best_rank"],
        primary["ci95"],
        "magnitude",
        magnitude["candidate_mae"],
        magnitude["best"],
        magnitude["best_mae"],
        magnitude["ci95"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["seal", "score"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    if a.action == "seal":
        files = [
            "inputs.npz",
            "source_forecasts.npz",
            "literature_forecasts.npz",
            "literature_scaled.npz",
            "cohort.json",
            "roster.tsv",
            "compound_map.tsv",
            "frozen_plan.md",
        ]
        (a.folder / "forecast_seal.json").write_text(
            json.dumps({k: digest(a.folder / k) for k in files}, indent=2) + "\n"
        )
    else:
        evaluate(a.folder)
