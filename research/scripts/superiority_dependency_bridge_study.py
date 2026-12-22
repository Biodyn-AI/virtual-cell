"""Prepare, seal and independently score the genetic-landmark-to-drug experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from superiority_dependency_bridge import family_bucket


def folders(root):
    return (
        root / "source-archives/organoid-fitness-published/depmap24q4",
        root / "analyses/2026-12-06-superiority-drug/source",
        root / "analyses/2026-12-05-multitask-drug/source",
    )


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def annotations(prism, gdsc, genes):
    p = pd.read_csv(prism / "primary-screen-replicate-collapsed-treatment-info.csv")
    p = p[
        p.screen_id.eq("HTS")
        & p.dose.eq(2.5)
        & p.moa.str.endswith(" inhibitor", na=False)
        & p.target.isin(genes)
    ]
    g = pd.read_csv(gdsc / "drug-name-map.csv", low_memory=False)
    g = g.loc[g.gdsc_drugid.notna(), ["gdsc_drugid", "gdsc_target"]].drop_duplicates()
    g = g.assign(drug=g.gdsc_drugid.str.split(";")).explode("drug")
    # Discard conflicting chemical annotations, including ambiguous multi-target records.
    g = (
        g.dropna()
        .groupby("drug")
        .gdsc_target.agg(lambda v: v.iloc[0] if v.nunique() == 1 else "")
    )
    return {
        "prism": dict(zip(p.column_name, p.target)),
        "gdsc2": g[g.isin(genes)].to_dict(),
    }


def load_responses(prism, gdsc, assay, ids, mapping):
    if assay == "prism":
        matrix = pd.read_csv(
            prism / "primary-screen-replicate-collapsed-logfold-change.csv",
            index_col=0,
            usecols=lambda v: v.startswith("Unnamed:") or v in mapping,
        )
        return matrix.reindex(index=ids, columns=list(mapping))
    frame = pd.read_csv(gdsc / "gdsc2.csv.gz", dtype={"DRUG_ID": str})
    frame = frame[frame.SANGER_MODEL_ID.isin(ids) & frame.DRUG_ID.isin(mapping)]
    return frame.pivot_table(
        index="SANGER_MODEL_ID", columns="DRUG_ID", values="AUC"
    ).reindex(index=ids, columns=list(mapping))


def prepare(root, out):
    dep, prism, gdsc = folders(root)
    meta = pd.read_csv(dep / "Model.csv", dtype=str, keep_default_na=False).set_index(
        "ModelID"
    )
    with np.load(root / "analyses/2026-12-05-fresh-sanger-ky/inputs.npz") as original:
        pilot = original["pilot"].tolist()
    genes_path = dep / "CRISPRGeneEffect.csv"
    header = pd.read_csv(genes_path, nrows=0).columns.tolist()
    symbols = [s.split(" (")[0] for s in header]
    unique = set(pd.Index(symbols)[~pd.Index(symbols).duplicated(keep=False)])
    maps = annotations(prism, gdsc, unique)
    wanted = set(pilot) | set().union(*(set(d.values()) for d in maps.values()))
    genetic = pd.read_csv(
        genes_path,
        usecols=[s for s, g in zip(header, symbols) if g in wanted or s == header[0]],
        index_col=0,
    )
    genetic.columns = [s.split(" (")[0] for s in genetic.columns]
    meta = meta.loc[meta.index.intersection(genetic.index)].sort_index()
    meta = meta[
        meta.PatientID.ne("")
        & meta.OncotreeLineage.ne("")
        & meta.ModelType.eq("Cell Line")
    ]
    pilot = [g for g in pilot if g in genetic]
    meta = meta[genetic.loc[meta.index, pilot].notna().mean(axis=1).ge(0.9)]
    group = meta.PatientID.map(family_bucket)
    aux = meta[group < 4].drop_duplicates("PatientID")
    pinfo = pd.read_csv(prism / "primary-screen-cell-line-info.csv")
    prism_ids = set(pinfo.loc[pinfo.passed_str_profiling.eq(True), "depmap_id"])
    # Only IDs enter eligibility. Outcomes for held families enter through the score command.
    gdsc_ids = set(
        pd.read_csv(gdsc / "gdsc2.csv.gz", usecols=["SANGER_MODEL_ID"]).SANGER_MODEL_ID
    )
    unique_sanger = set(
        meta.loc[~meta.SangerModelID.duplicated(keep=False), "SangerModelID"]
    )
    roster = {}
    for assay, mapping in maps.items():
        eligible = (
            meta.index.isin(prism_ids)
            if assay == "prism"
            else meta.SangerModelID.isin(unique_sanger & gdsc_ids)
        )
        cases = meta[eligible & (group >= 4)].drop_duplicates("PatientID")
        sample_ids = cases.index if assay == "prism" else cases.SangerModelID
        b = group.loc[cases.index].to_numpy()
        train = b < 8
        history = load_responses(
            prism, gdsc, assay, np.asarray(sample_ids)[train], mapping
        )
        keep = history.count().ge(40) & history.std().gt(1e-8)
        history = history.loc[:, keep]
        drugs = history.columns.to_numpy(str)
        gene_names = sorted({mapping[d] for d in drugs})
        aux_y = genetic.loc[aux.index, gene_names]
        if aux_y.count().min() < 40:
            raise ValueError("Insufficient independent dependency measurements")
        if not set(cases.PatientID).isdisjoint(aux.PatientID):
            raise ValueError("Patient overlap between genetic source and assay")
        np.savez_compressed(
            out / f"{assay}_inputs.npz",
            aux_x=genetic.loc[aux.index, pilot].to_numpy("f4"),
            aux_measured=aux_y.to_numpy("f4"),
            x=genetic.loc[cases.index, pilot].to_numpy("f4"),
            direct=np.array([pilot.index(g) if g in pilot else -1 for g in gene_names]),
            y=history.to_numpy("f4"),
            tissue=cases.OncotreeLineage.to_numpy(str),
            training=train,
            ids=np.asarray(sample_ids, dtype=str),
            model_ids=cases.index.to_numpy(str),
            patients=cases.PatientID.to_numpy(str),
            bucket=b,
            drugs=drugs,
            gene_names=np.array(gene_names),
            target_index=np.array([gene_names.index(mapping[d]) for d in drugs]),
            aux_patients=aux.PatientID.to_numpy(str),
            pilot=np.array(pilot),
        )
        roster[assay] = dict(
            genetic_source=len(aux),
            drug_history=int(train.sum()),
            landmarks=len(pilot),
            held=[int(np.sum(b == i)) for i in (8, 9)],
            targets=len(gene_names),
            drugs=len(drugs),
        )
    (out / "roster.json").write_text(json.dumps(roster, indent=2) + "\n")
    print(roster)


def review(root, out):
    _, prism, gdsc = folders(root)
    seals = json.loads((out / "forecast_seal.json").read_text())
    for name, expected in seals.items():
        if digest(out / name) != expected:
            raise ValueError("Sealed inputs or predictions changed")
    scores = {}
    for assay in ("prism", "gdsc2"):
        with np.load(out / f"{assay}_forecasts.npz") as f:
            names = f["names"].tolist()
            prediction = f["values"]
            ids = f["ids"]
            drugs = f["drugs"]
            buckets = f["bucket"]
        truth = load_responses(prism, gdsc, assay, ids, dict.fromkeys(drugs)).to_numpy()
        np.savez_compressed(
            out / f"{assay}_held.npz", ids=ids, drugs=drugs, observed=truth
        )
        for label, mask in (
            ("held_a", buckets == 8),
            ("held_b", buckets == 9),
            ("pooled", buckets >= 8),
        ):
            mask = mask & np.any(np.isfinite(truth), axis=1)
            y = truth[mask]
            forecast = prediction[:, mask]
            loss = np.nanmean(abs(forecast - y), axis=2)
            center = loss.mean(axis=1)
            active = names.index("coupled")
            other = np.flatnonzero(np.arange(len(names)) != active)
            best = other[np.argmin(center[other])]
            rng = np.random.default_rng(1285)
            draws = rng.integers(len(y), size=(3000, len(y)))
            values = loss[:, draws].mean(axis=-1)
            gain = values[other].min(axis=0) - values[active]
            rhos = {}
            for name, pred in zip(names, forecast):
                correlations = []
                for actual, estimated in zip(y.T, pred.T):
                    keep = np.isfinite(actual)
                    if keep.sum() >= 8 and np.std(actual[keep]) > 0:
                        correlations.append(
                            float(spearmanr(actual[keep], estimated[keep]).statistic)
                            if np.ptp(estimated[keep]) > 0
                            else 0.0
                        )
                rhos[name] = float(np.mean(correlations))
            scores[f"{assay}/{label}"] = dict(
                families=len(y),
                compounds=len(drugs),
                observations=int(np.isfinite(y).sum()),
                mae=dict(zip(names, center)),
                mean_within_drug_spearman=rhos,
                best=names[best],
                gain_vs_best=float(center[best] - center[active]),
                reselected_ci=np.quantile(gain, [0.025, 0.975]).tolist(),
                gain_vs_shuffled=float(
                    center[names.index("shuffled_coupling")] - center[active]
                ),
            )
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "seal", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "prepare":
        prepare(a.root, a.out)
    elif a.command == "seal":
        paths = [
            a.out / f"{assay}_{kind}.npz"
            for assay in ("prism", "gdsc2")
            for kind in ("inputs", "forecasts")
        ]
        (a.out / "forecast_seal.json").write_text(
            json.dumps({f.name: digest(f) for f in paths}, indent=2) + "\n"
        )
    else:
        review(a.root, a.out)
