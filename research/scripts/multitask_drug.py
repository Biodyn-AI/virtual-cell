"""Cross-assay forecasts of Sanger compound response from a short Broad pilot."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize, special, stats
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor


def hash_id(identifier):
    return int.from_bytes(
        hashlib.sha256(("multitask-drug-v1|" + str(identifier)).encode()).digest()[:8], "big"
    )


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def match_donors(meta, broad, sanger_ids):
    meta = meta.loc[meta.PatientID.ne("") & meta.SangerModelID.ne("")].copy()

    def norm(text):
        return re.sub(r"[^A-Z0-9]", "", str(text).upper())

    # One physical ID must resolve to one DepMap model in both sources.
    meta = meta.loc[
        ~meta.SangerModelID.duplicated(keep=False) & meta.SangerModelID.isin(sanger_ids)
    ]
    names = defaultdict(set)
    for row in meta.itertuples():
        for name in (row.CellLineName, row.StrippedCellLineName):
            if name:
                names[norm(name)].add(row.ModelID)
    broad = broad.loc[broad.snp_fp_status.eq("SNP-matched-reference")].copy()
    broad["canonical"] = broad.ccl_name.map(norm)
    broad = broad.loc[
        ~broad.canonical.duplicated(keep=False)
        & ~broad.canonical.isin({"NCIH524", "JHH6", "BFTC905", "BFTC909"})
    ]
    links = [
        (row.index_ccl, next(iter(names[row.canonical])))
        for row in broad.itertuples()
        if len(names[row.canonical]) == 1
    ]
    matches = pd.DataFrame(links, columns=["index_ccl", "ModelID"])
    matches = matches.loc[~matches.ModelID.duplicated(keep=False)].merge(
        meta, on="ModelID", validate="one_to_one"
    )
    return matches.sort_values("ModelID").drop_duplicates("PatientID").reset_index(drop=True)


def disjoint_chemistry(table, sanger_ids):
    # The paper's canonical row groups salts/synonyms; also exclude drugs
    # sharing a 14-letter connectivity block in ANY of its alternate keys.
    def ids(values):
        return {int(t) for t in values.split(";") if t.strip().isdigit()}

    key_fields = [c for c in table if c.endswith("inchikey")]
    source = defaultdict(set)
    target = defaultdict(set)
    variants = defaultdict(set)
    for row in table.fillna("").to_dict("records"):
        primary = row["inchikey"].split("-")[0]
        if not re.fullmatch("[A-Z]{14}", primary):
            continue
        variants[primary].update(re.findall(r"([A-Z]{14})-", ";".join(row[f] for f in key_fields)))
        for drug in ids(row["gdsc_drugid"]) & sanger_ids:
            target[drug].add(primary)
        for drug in ids(row["ctrp2_master_cpd_id"]):
            source[drug].add(primary)
    forbidden = set().union(*(variants[key] | {key} for keys in target.values() for key in keys))
    outputs = {drug: next(iter(keys)) for drug, keys in target.items() if len(keys) == 1}
    inputs = {
        drug: next(iter(keys))
        for drug, keys in source.items()
        if len(keys) == 1 and not any((variants[key] | {key}) & forbidden for key in keys)
    }
    return inputs, outputs


def select_pilots(pilots, drug_ids, budget):
    valid = np.isfinite(pilots)
    coverage = valid.sum(axis=0)
    order = np.lexsort((drug_ids, -coverage))
    pool = order[coverage[order] >= 0.75 * len(pilots)][:64]
    if len(pool) < budget:
        raise ValueError("Insufficient well-measured chemically disjoint compounds")
    centered = pilots[:, pool] - np.nanmean(pilots[:, pool], axis=0)
    residual = np.nan_to_num(centered)
    selected = []
    for _ in range(budget):
        variance = (residual**2).sum(axis=0)
        best = np.lexsort((drug_ids[pool], -variance))[0]
        if variance[best] < 1e-10:
            raise ValueError("Broad pilot matrix lacks independent measurements")
        selected.append(pool[best])
        direction = residual[:, best] / np.linalg.norm(residual[:, best])
        residual -= np.outer(direction, direction @ residual)
    return np.array(selected)


def extract_xlsx(source, release="gdsc2"):
    import openpyxl

    book = openpyxl.load_workbook(source / (release + ".xlsx"), read_only=True, data_only=True)
    sheet = book.active
    sheet.reset_dimensions()  # The release records A1:A1 despite containing the complete table.
    rows = iter(sheet.values)
    columns = next(rows)
    names = ["SANGER_MODEL_ID", "DRUG_ID", "DRUG_NAME", "AUC"]
    positions = [columns.index(n) for n in names]
    with gzip.open(source / (release + ".csv.gz.partial"), "wt") as stream:
        out = csv.writer(stream)
        out.writerow(names)
        for row in rows:
            out.writerow([row[j] for j in positions])
    book.close()
    (source / (release + ".csv.gz.partial")).replace(source / (release + ".csv.gz"))


def prepare(root):
    source = root / "source"
    if not (source / "gdsc2.csv.gz").exists():
        extract_xlsx(source)
    sanger = pd.read_csv(source / "gdsc2.csv.gz")
    meta = pd.read_csv(source / "model.csv", keep_default_na=False)
    mapping = pd.read_csv(source / "drug-name-map.csv", dtype=str, keep_default_na=False)
    inputs, outputs = disjoint_chemistry(mapping, set(sanger.DRUG_ID))
    with zipfile.ZipFile(source / "ctrp22.zip") as archive:

        def read(name):
            return pd.read_table(archive.open("v22." + name + ".txt"))

        broad_lines = read("meta.per_cell_line")
        drugs = read("meta.per_compound")
        broad = read("data.auc_sensitivities").merge(
            drugs[["index_cpd", "master_cpd_id"]], on="index_cpd", validate="many_to_one"
        )
    lines = match_donors(meta, broad_lines, set(sanger.SANGER_MODEL_ID))
    historical = lines.PatientID.map(lambda x: hash_id(x) % 10 >= 3).to_numpy()
    source_matrix = broad.pivot_table(
        index="index_ccl", columns="master_cpd_id", values="area_under_curve"
    ).reindex(lines.index_ccl)
    # Pick a single most-complete historical source compound per connectivity.
    available = source_matrix.count().index.intersection(inputs)
    coverage = source_matrix[available].iloc[historical].count()
    ranked = sorted(available, key=lambda drug: (-coverage[drug], int(drug)))
    ids = []
    seen = set()
    for drug in ranked:
        if inputs[drug] not in seen:
            seen.add(inputs[drug])
            ids.append(drug)
    ids = np.array(sorted(ids))
    candidate = source_matrix[ids].to_numpy()
    pilot_ids = ids[select_pilots(candidate[historical], ids, 16)]
    X = source_matrix[pilot_ids].to_numpy()
    complete = np.isfinite(X).sum(axis=1) >= 12
    lines = lines.loc[complete].reset_index(drop=True)
    X = X[complete]
    historical = historical[complete]
    response = sanger.pivot_table(index="SANGER_MODEL_ID", columns="DRUG_ID", values="AUC").reindex(
        lines.SangerModelID
    )
    old = response.iloc[historical]
    eligible = (old.count() >= 0.8 * len(old)) & (old.std() > 0)
    ranked = sorted(
        (drug for drug in old.columns[eligible] if drug in outputs),
        key=lambda d: (-old[d].count(), int(d)),
    )
    ids = []
    seen = set()
    for drug in ranked:
        if outputs[drug] not in seen:
            ids.append(drug)
            seen.add(outputs[drug])
    ids = np.array(sorted(ids))
    Y = response[ids].to_numpy()
    if not (len(ids) > 10 and historical.sum() > 80 and (~historical).sum() > 25):
        raise ValueError("Too few eligible paired drugs or cell line donors")
    if set(lines.loc[historical, "PatientID"]) & set(lines.loc[~historical, "PatientID"]):
        raise AssertionError("Donor appears on both sides")
    tissue = lines.OncotreeLineage.replace("", "Unspecified").to_numpy(str)
    model = lines.ModelID.to_numpy(str)
    patient = lines.PatientID.to_numpy(str)
    np.savez_compressed(
        root / "history.npz",
        X=X[historical],
        Y=Y[historical],
        patients=patient[historical],
        tissues=tissue[historical],
        models=model[historical],
        targets=ids,
        pilots=pilot_ids,
    )
    np.savez_compressed(
        root / "held_pilots.npz",
        X=X[~historical],
        patients=patient[~historical],
        tissues=tissue[~historical],
        models=model[~historical],
        targets=ids,
        pilots=pilot_ids,
    )
    np.savez_compressed(
        root / "held_outcomes.npz", Y=Y[~historical], patients=patient[~historical], targets=ids
    )
    drugnames = (
        sanger[["DRUG_ID", "DRUG_NAME"]].drop_duplicates("DRUG_ID").set_index("DRUG_ID").DRUG_NAME
    )
    pilotnames = drugs.set_index("master_cpd_id").cpd_name
    manifest = {
        "matched_before_pilot_filter": int(complete.size),
        "history": int(historical.sum()),
        "held": int((~historical).sum()),
        "tissues": int(lines.OncotreeLineage.nunique()),
        "pilots": {str(k): str(pilotnames[k]) for k in pilot_ids},
        "targets": {str(k): str(drugnames[k]) for k in ids},
        "source_sha256": {
            f.name: checksum(f) for f in sorted(source.iterdir()) if not f.name.endswith(".partial")
        },
    }
    (root / "cohort.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        "Prepared",
        len(lines),
        "models,",
        historical.sum(),
        "history,",
        (~historical).sum(),
        "held,",
        len(ids),
        "targets",
        flush=True,
    )


def historical_inputs(X, new):
    median = np.nanmedian(X, axis=0)
    scale = np.nanstd(X, axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    return (np.where(np.isfinite(X), X, median) - median) / scale, (
        np.where(np.isfinite(new), new, median) - median
    ) / scale


def blend_weights(forecasts, outcomes):
    valid = np.isfinite(outcomes)
    matrix = forecasts[:, valid]
    label = outcomes[valid]
    n = len(forecasts)

    def loss(weight):
        delta = weight @ matrix - label
        return np.mean(np.abs(delta)), matrix @ np.sign(delta) / len(label)

    optimum = optimize.minimize(
        loss,
        np.ones(n) / n,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}
        ],
        options={"ftol": 1e-11, "maxiter": 400},
    )
    if not optimum.success:
        raise RuntimeError(optimum.message)
    w = np.maximum(optimum.x, 0)
    return w / w.sum()


def base_forecasts(X, Y, tissues, patients, new, new_tissues, bounded=False):
    from vhcell.landmark_transfer import fit_landmark_transfer

    # Inputs of the drug-specific models are normalized using history alone.
    train, test = historical_inputs(X, new)
    median = np.nanmedian(Y, axis=0)
    pred = {"median": np.broadcast_to(median, (len(new), len(median))).copy()}
    tissue_pred = pred["median"].copy()
    for tissue in np.unique(new_tissues):
        take = tissues == tissue
        if take.sum() >= 4:
            # Small lineages are shrunk toward the global median.
            m = np.nanmedian(Y[take], axis=0)
            n = np.isfinite(Y[take]).sum(axis=0)
            tissue_pred[new_tissues == tissue] = np.where(
                n > 0, (np.nan_to_num(m) * n + 4 * median) / (n + 4), median
            )
    pred["tissue_median"] = tissue_pred
    dist = cdist(test, train, metric="sqeuclidean")
    neighbours = np.argsort(dist, axis=1)
    for k in (7, 21, 51):
        idx = neighbours[:, :k]
        values = Y[idx]
        weights = (1 / np.maximum(np.sqrt(np.take_along_axis(dist, idx, axis=1)), 1e-4))[:, :, None]
        sums = np.sum(weights * np.isfinite(values), axis=1)
        pred[f"knn_{k}"] = np.divide(
            np.nansum(weights * values, axis=1), sums, out=pred["median"].copy(), where=sums > 0
        )
    prior = np.nanmean(Y, axis=0)
    filled = np.where(np.isfinite(Y), Y, prior)
    pairdist = cdist(train, train, metric="sqeuclidean")
    bandwidth = np.median(pairdist[np.triu_indices(len(train), 1)])
    ktrain = np.exp(-pairdist / max(bandwidth, 1e-8))
    ktest = np.exp(-dist / max(bandwidth, 1e-8))
    # Fit ridge and nonlinear curves on each target's genuinely observed training examples.
    for scale in ("ridge", "logit"):
        for alpha in (1.0, 16.0, 96.0):
            pred[f"{scale}_{alpha:g}"] = np.empty_like(pred["median"])
    for alpha in (0.1, 1.0):
        pred[f"rbf_{alpha:g}"] = np.empty_like(pred["median"])
    for j in range(Y.shape[1]):
        known = np.isfinite(Y[:, j])
        x = train[known]
        y = Y[known, j]
        mean = x.mean(axis=0)
        x = x - mean
        vals, vecs = linalg.eigh(x.T @ x, check_finite=False)
        axes = (test - mean) @ vecs
        for scale, obs in [("ridge", y), ("logit", special.logit(np.clip(y, 1e-4, 1 - 1e-4)))]:
            center = obs.mean()
            projected = (vecs.T @ x.T) @ (obs - center)
            for alpha in (1.0, 16.0, 96.0):
                curve = center + axes @ (projected / (np.maximum(vals, 0) + alpha))
                pred[f"{scale}_{alpha:g}"][:, j] = (
                    special.expit(curve) if scale == "logit" else np.clip(curve, 0, 1)
                )
        block = ktrain[np.ix_(known, known)]
        kernel = ktest[:, known]
        for alpha in (0.1, 1.0):
            weights = linalg.solve(
                block + np.eye(len(block)) * alpha, y - y.mean(), assume_a="pos", check_finite=False
            )
            pred[f"rbf_{alpha:g}"][:, j] = np.clip(y.mean() + kernel @ weights, 0, 1)
    # Standardize output dispersion so a few high-variance drugs cannot decide every split.
    scale = np.maximum(np.nanstd(Y, axis=0), 1e-5)
    for leaf in (2, 8):
        forest = ExtraTreesRegressor(
            n_estimators=96, min_samples_leaf=leaf, max_features=1.0, random_state=47, n_jobs=1
        )
        forest.fit(train, (filled - prior) / scale)
        pred[f"extratrees_{leaf}"] = forest.predict(test) * scale + prior
    pred["shared_landmark"] = fit_landmark_transfer(X, Y, patients).predict(new)
    if bounded:
        logits = special.logit(np.clip(Y, 1e-4, 1 - 1e-4))
        pred["shared_logit"] = special.expit(
            fit_landmark_transfer(X, logits, patients).predict(new)
        )
    return pred


def historical_logit_offset(measured, crossfit):
    residual = special.logit(np.clip(measured, 1e-4, 1 - 1e-4)) - special.logit(
        np.clip(crossfit, 1e-4, 1 - 1e-4)
    )
    n = np.isfinite(residual).sum(axis=0)
    return np.nan_to_num(np.nanmedian(residual, axis=0)) * n / (n + 40)


def correct_offset(prediction, offset):
    return special.expit(special.logit(np.clip(prediction, 1e-4, 1 - 1e-4)) + offset)


def fit(root, bounded=False):
    from vhcell.landmark_transfer import fit_landmark_transfer

    h = np.load(root / "history.npz", allow_pickle=False)
    r = np.load(root / "held_pilots.npz", allow_pickle=False)
    if len(set(h["patients"])) != len(h["patients"]) or set(h["patients"]) & set(r["patients"]):
        raise ValueError("Expected disjoint patients with one model each")
    folds = np.empty(len(h["patients"]), int)
    folds[np.argsort([hash_id(x) for x in h["patients"]])] = np.arange(len(folds)) % 4
    oof = {}
    for fold in range(4):
        hold = folds == fold
        predictions = base_forecasts(
            h["X"][~hold],
            h["Y"][~hold],
            h["tissues"][~hold],
            h["patients"][~hold],
            h["X"][hold],
            h["tissues"][hold],
            bounded,
        )
        for name, val in predictions.items():
            oof.setdefault(name, np.empty(h["Y"].shape))[hold] = val
    forecast = base_forecasts(
        h["X"], h["Y"], h["tissues"], h["patients"], r["X"], r["tissues"], bounded
    )
    # Tissue identity is privileged metadata and is never part of the pilot-only learner.
    sources = [n for n in forecast if n not in ("tissue_median", "shared_logit")]
    weights = blend_weights(np.stack([oof[n] for n in sources]), h["Y"])
    forecast["drug_adapted"] = np.einsum(
        "i,ijk->jk", weights, np.stack([forecast[n] for n in sources])
    )
    if bounded:
        adjusted = []
        for name in ("logit_96", "shared_logit"):
            offset = historical_logit_offset(h["Y"], oof[name])
            forecast[name + "_corrected"] = correct_offset(forecast[name], offset)
            nested = np.empty_like(oof[name])
            for fold in range(4):
                hold = folds == fold
                nested[hold] = correct_offset(
                    oof[name][hold], historical_logit_offset(h["Y"][~hold], oof[name][~hold])
                )
            adjusted.append(nested)
        bounded_weights = blend_weights(np.stack(adjusted), h["Y"])
        forecast["bounded_candidate"] = sum(
            w * forecast[name + "_corrected"]
            for w, name in zip(bounded_weights, ("logit_96", "shared_logit"))
        )
    # Persist the shared model as a directly usable fixed-parameter predictor.
    shared = fit_landmark_transfer(h["X"], h["Y"], h["patients"])
    shared.save(root / "shared_model.npz")
    np.savez_compressed(root / "predictions.npz", **forecast)
    np.savez_compressed(root / "history_predictions.npz", **oof)
    seal = {
        "pilots_sha256": checksum(root / "held_pilots.npz"),
        "history_sha256": checksum(root / "history.npz"),
        "forecasts_sha256": checksum(root / "predictions.npz"),
        "shared_model_sha256": checksum(root / "shared_model.npz"),
        "weights": dict(zip(sources, weights.tolist())),
        "models": list(forecast),
    }
    if bounded:
        seal["bounded_weights"] = bounded_weights.tolist()
    (root / "forecast_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print("Sealed", len(forecast), "predictions for", len(r["patients"]), "receivers", flush=True)


def mean_rank(a, b):
    correlations = []
    for i in range(a.shape[1]):
        valid = np.isfinite(a[:, i]) & np.isfinite(b[:, i])
        x = a[valid, i]
        y = b[valid, i]
        if len(x) >= 8 and np.ptp(y) > 1e-10:
            correlations.append(
                float(stats.spearmanr(x, y).statistic) if np.ptp(x) > 1e-10 else 0.0
            )
    return float(np.mean(correlations))


def score(root):
    seal = json.loads((root / "forecast_seal.json").read_text())
    if checksum(root / "predictions.npz") != seal["forecasts_sha256"]:
        raise ValueError("Frozen forecasts changed")
    f = np.load(root / "predictions.npz")
    h = np.load(root / "history.npz")
    x = np.load(root / "held_pilots.npz")
    y = np.load(root / "held_outcomes.npz")
    assert np.array_equal(x["patients"], y["patients"]) and np.array_equal(
        x["targets"], y["targets"]
    )
    Y = y["Y"]
    patient = x["patients"]
    tissues = x["tissues"]
    predictions = np.stack([f[name] for name in f.files])
    if not np.all(np.isfinite(predictions)) or (np.isfinite(Y).sum(axis=1) == 0).any():
        raise ValueError("Scoring support differs by method or empty receiving patient")
    errors = np.nanmean(np.abs(predictions - Y), axis=2)
    rng = np.random.default_rng(4137)
    draws = rng.integers(0, len(patient), size=(3000, len(patient)))
    means = errors[:, draws].mean(axis=2)
    scores = {}
    for i, name in enumerate(f.files):
        others = np.arange(len(f.files)) != i
        delta = means[others].min(axis=0) - means[i]
        scores[name] = {
            "mae": float(errors[i].mean()),
            "rank": mean_rank(predictions[i], Y),
            "rank_tissue_adjusted": mean_rank(
                predictions[i] - f["tissue_median"], Y - f["tissue_median"]
            ),
            "gain_vs_strongest": float(errors[others].mean(axis=1).min() - errors[i].mean()),
            "gain_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    # Permute predictions within tissue. Keep singleton lineages out of the comparison.
    groups = [np.flatnonzero(tissues == t) for t in np.unique(tissues) if (tissues == t).sum() > 1]
    pool = np.concatenate(groups)
    perms = np.tile(np.arange(len(patient)), (1000, 1))
    for permutation in perms:
        for idx in groups:
            permutation[idx] = rng.permutation(idx)
    for name in ["shared_landmark", "drug_adapted"]:
        observed = np.nanmean(np.abs(f[name] - Y), axis=1)[pool].mean()
        shuffled = np.array(
            [np.nanmean(np.abs(f[name][p[pool]] - Y[pool]), axis=1).mean() for p in perms]
        )
        scores[name]["within_tissue_swap"] = {
            "patients": len(pool),
            "gain": float(shuffled.mean() - observed),
            "p_one_sided": float((1 + (shuffled <= observed).sum()) / (1 + len(shuffled))),
        }
    report = {
        "historical": len(h["patients"]),
        "held": len(patient),
        "tissues": len(set(tissues)),
        "targets": len(y["targets"]),
        "pilot_drugs": len(x["pilots"]),
        "measurements": int(np.isfinite(Y).sum()),
        "outcomes_sha256": checksum(root / "held_outcomes.npz"),
        "forecasts_sha256": seal["forecasts_sha256"],
        "scores": scores,
    }
    (root / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        [
            (n, round(s["mae"], 6), round(s["rank"], 4))
            for n, s in sorted(scores.items(), key=lambda x: x[1]["mae"])[:6]
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "fit", "fit-bounded", "score"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    {
        "prepare": prepare,
        "fit": fit,
        "fit-bounded": lambda path: fit(path, bounded=True),
        "score": score,
    }[args.stage](args.root)
