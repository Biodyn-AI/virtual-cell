"""Independently audit the basal RNA inputs and donor-weighted adherent-organoid scores."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

STUDY = "2026-12-05-organoid-adherent-transfer"


def read_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def donor_scores(y, pred, tissue, frequency):
    """Use pairwise contrasts to center each gene exactly within resampled donor groups."""
    pred = np.asarray(pred, dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError(
            "Missing predictions must be addressed on common gene/donor support"
        )
    if np.any(np.isfinite(y).sum(axis=1) == 0):
        raise ValueError("Cannot calculate error for an unobserved donor")
    mae = np.nanmean(abs(y - pred), axis=1)
    result = {"mae": frequency @ mae / frequency.sum(1)}
    for label, groups in (("specificity", np.zeros(len(y))), ("within_tissue", tissue)):
        moments = np.zeros((len(frequency), 3))
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            masks, inv = np.unique(
                np.isfinite(y[members]).T, axis=0, return_inverse=True
            )
            for pattern, valid in enumerate(masks):
                donors = members[valid]
                if len(donors) < 2:
                    continue
                left, right = np.triu_indices(len(donors), k=1)
                w = frequency[:, donors]
                fw = w[:, left] * w[:, right]
                total = w.sum(1, keepdims=True)
                scale = np.divide(fw, total, out=np.zeros_like(fw), where=total > 0)
                columns = np.flatnonzero(inv == pattern)
                a = y[np.ix_(donors[left], columns)] - y[np.ix_(donors[right], columns)]
                b = (
                    pred[np.ix_(donors[left], columns)]
                    - pred[np.ix_(donors[right], columns)]
                )
                pair_moments = np.array(
                    [(a * b).sum(1), (a * a).sum(1), (b * b).sum(1)]
                ).T
                moments += scale @ pair_moments
        denom = np.sqrt(moments[:, 1] * moments[:, 2])
        result[label] = np.divide(
            moments[:, 0], denom, out=np.zeros_like(denom), where=denom > 1e-14
        )
    return result


def query_audit(root):
    """Read only query RNA, laboratory metadata, source gene labels and archived request receipts."""
    src = root / "source-archives"
    run = root / "analyses" / STUDY
    metadata = src / "2026-12-05-broad-organoid-cohort-metadata"
    rows = read_csv(run / "roster.csv")
    independent = {
        r["ScreenID"]: r for r in read_csv(metadata / "other_organoid_screens.csv")
    }
    original = read_csv(metadata / "broad_organoid_26q3_crosswalk.csv")
    former = {r["PatientID"] for r in original}
    assert len(rows) == len(independent) == len({r["PatientID"] for r in rows}) == 14
    for r in rows:
        rec = independent[r["ScreenID"]]
        assert all(
            rec[k] == r[k]
            for k in (
                "ModelID",
                "ModelConditionID",
                "PatientID",
                "ScreenType",
                "CellFormat",
            )
        )
        assert r["primary"] == str(r["PatientID"] not in former)
    assert sum(r["primary"] == "True" for r in rows) == 12
    features = json.loads(
        (src / "2026-12-05-broad-organoid-rna-identity/feature-ids.json").read_text()
    )
    ids = [r["id"] for r in features]
    direct = defaultdict(set)
    official = defaultdict(set)
    alias = defaultdict(set)
    for r in features:
        direct[r["label"]].add(r["id"])
    live = set(ids)
    with gzip.open(
        src / "organoid-fitness-published/Homo_sapiens.gene_info.gz", "rt"
    ) as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r["GeneID"] in live:
                official[r["Symbol"]].add(r["GeneID"])
                for key in r["Synonyms"].split("|"):
                    if key != "-":
                        alias[key].add(r["GeneID"])
    with np.load(run / "query.npz") as bank:
        query = bank["tpm"]
        query_ids = bank["ids"].tolist()
        genes = bank["genes"].tolist()
    with np.load(
        root / "analyses/2026-11-30-organoid-fitness/org_inputs.npz"
    ) as historical:
        assert list(historical["genes"]) == genes
        med = np.median(historical["expr"][~historical["held"]], axis=0)
    by_feature = {}
    raw = src / STUDY / "expression"
    req = json.loads((raw / "requests.json").read_text())
    assert req["samples"] == query_ids and len(query_ids) == 14
    hashes = {}
    for b in req["blocks"]:
        jf = raw / b["name"]
        assert read_hash(jf) == b["sha256"]
        hashes[jf.name] = b["sha256"]
        with gzip.open(jf, "rt") as f:
            block = json.load(f)
        assert not set(by_feature) & set(block) and all(
            set(x) == set(query_ids) for x in block.values()
        )
        by_feature.update(block)
    assert set(by_feature) == set(ids)
    stages = Counter()
    fallback = []
    delta = 0.0
    for j, g in enumerate(genes):
        resolved = None
        for stage, match in (
            ("release_symbol", direct[g]),
            ("official_symbol", official[g]),
            ("unique_synonym", alias[g]),
        ):
            if len(match) == 1:
                resolved = next(iter(match))
                break
            if len(match) > 1 and stage != "release_symbol":
                break
        if resolved:
            stages[stage] += 1
            base = np.array([by_feature[resolved][u] for u in query_ids], dtype=float)
            base = np.where(np.isfinite(base), base, float(med[j]))
        else:
            stages["source_median"] += 1
            fallback.append(g)
            base = np.full(len(query_ids), float(med[j]))
        delta = max(delta, float(np.max(abs(base - np.log2(1.0 + query[:, j])))))
    expected = json.loads((run / "query.json").read_text())
    assert (
        set(expected["unmapped"]) == set(fallback)
        and read_hash(run / "query.npz") == expected["query_sha256"]
    )
    assert delta < 3e-6
    return dict(
        models=len(rows),
        primary=sum(r["primary"] == "True" for r in rows),
        unique_assay_features=len(ids),
        mapped_counts=dict(stages),
        source_median_genes=fallback,
        max_abs_inverse_tpm_error=delta,
        expression_block_checksums_verified=len(hashes),
        query_sha256=read_hash(run / "query.npz"),
        primary_tissues=dict(
            Counter(r["tissue"] for r in rows if r["primary"] == "True")
        ),
        all_tissues=dict(Counter(r["tissue"] for r in rows)),
    )


def duplicate_input_check(root):
    """Report uncentered RNA proximity as an assay input check across the registered cohorts."""
    studies = root / "analyses"
    src = root / "source-archives"
    run = studies / STUDY
    publicly_named = {
        r["label"]
        for r in json.loads(
            (
                src / "2026-12-05-broad-organoid-rna-identity/feature-ids.json"
            ).read_text()
        )
    }
    cross = read_csv(
        src
        / "2026-12-05-broad-organoid-cohort-metadata/broad_organoid_26q3_crosswalk.csv"
    )
    donor = {r["ManuscriptModelID"]: r["PatientID"] for r in cross}
    roster = read_csv(run / "roster.csv")
    with (
        np.load(run / "query.npz") as q,
        np.load(studies / "2026-11-30-organoid-assay/priors.npz") as pr,
        np.load(studies / "2026-11-30-organoid-fitness/org_inputs.npz") as sg,
    ):
        cols = [i for i, g in enumerate(pr["genes"]) if g in publicly_named]
        genes = pr["genes"][cols]
        q_lookup = {g: i for i, g in enumerate(q["genes"])}
        sg_lookup = {g: i for i, g in enumerate(sg["genes"])}
        expr = np.log2(1 + q["tpm"][:, [q_lookup[g] for g in genes]])
        assert list(q["ids"]) == [r["ModelID"] for r in roster]
        history = {
            "Broad_94_original_dome": (pr["ids"], pr["qx"][:, cols]),
            "Broad_1046_training": (pr["line_ids"], pr["lx"][:, cols]),
            "Sanger_106_training": (
                sg["ids"][~sg["held"]],
                sg["expr"][~sg["held"]][:, [sg_lookup[g] for g in genes]],
            ),
        }
    groups = {}
    for name, (ids, x) in history.items():
        assert np.isfinite(x).all()
        # Calculate one query at a time to keep the 1,046-line source array bounded.
        pairs = []
        for r, q in zip(roster, expr):
            residual = x - q
            rmse = np.sqrt(np.mean(residual**2, axis=1))
            j = int(rmse.argmin())
            rel = np.array([donor.get(i) == r["PatientID"] for i in ids])
            pairs.append(
                {
                    "query": r["ModelID"],
                    "primary": r["primary"] == "True",
                    "nearest_id": str(ids[j]),
                    "nearest_rmse": float(rmse[j]),
                    "closest_supnorm": float(np.min(np.max(abs(residual), axis=1))),
                    "known_relative_rmse": (
                        float(rmse[rel].min()) if np.any(rel) else None
                    ),
                    "known_relative_id": (
                        str(ids[np.flatnonzero(rel)[0]]) if np.any(rel) else None
                    ),
                }
            )
        groups[name] = pairs
    return {
        "genes": len(genes),
        "raw_RNA_units": "log2(TPM + 1)",
        "comparisons": groups,
    }


def study_scores(root, responses, seed=5102026, replicates=4000):
    """Call only after the parent has confirmed the global seal and retrieved the assay."""
    study = root / "analyses" / STUDY
    # Verify both banks and their upstream inputs before opening any response chunk.
    seal = json.loads((study / "global_seal.json").read_text())
    for fname, digest in seal["files"].items():
        if read_hash(study / fname) != digest:
            raise ValueError(f"Forecast or input changed after registration: {fname}")
    rows = read_csv(study / "roster.csv")
    screens = [r["ScreenID"] for r in rows]
    ids = [r["ModelID"] for r in rows]
    donors = [r["PatientID"] for r in rows]
    tissues = np.array([r["tissue"] for r in rows])
    assert len(set(donors)) == len(rows) == len(set(screens)) == 14
    primary = np.array([r["primary"] == "True" for r in rows])
    assert primary.sum() == 12
    features = json.loads(
        (
            root / "source-archives/2026-12-05-broad-nextgen-index/screen-features.json"
        ).read_text()
    )
    gene_id = {x["label"]: x["id"] for x in features}
    assert len(gene_id) == len(features)
    raw = {}
    for path in sorted(responses.glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            block = json.load(stream)
        if set(block) & set(raw) or any(
            set(row) != set(screens) for row in block.values()
        ):
            raise ValueError(
                "An assay block has duplicate genes or an unexpected experiment"
            )
        raw.update(block)
    if not raw:
        raise ValueError("No assay response blocks present at supplied path")
    report = {
        "global_seal_utc": seal["utc"],
        "global_seal_sha256": read_hash(study / "global_seal.json"),
        "source_response_blocks": {
            p.name: read_hash(p) for p in sorted(responses.glob("*.json.gz"))
        },
        "panels": {},
    }
    for panel, filename in (
        ("all", "project_forecasts.npz"),
        ("published", "shared_forecasts.npz"),
        ("isozyme_all", "project_forecasts.npz"),
        ("isozyme_published", "shared_forecasts.npz"),
    ):
        with np.load(study / filename) as bank:
            assert len(bank["genes"]) == len(set(bank["genes"])) and set(
                bank["ids"]
            ) == set(ids)
            order = {mid: i for i, mid in enumerate(bank["ids"])}
            preds = bank["forecasts"][:, [order[m] for m in ids]]
            methods = bank["methods"].tolist()
            genes = bank["genes"].tolist()
        if panel.startswith("isozyme"):
            with np.load(study / "isozyme_forecasts.npz") as mechanism:
                imids = {mid: i for i, mid in enumerate(mechanism["ids"])}
                imgenes = {g: i for i, g in enumerate(mechanism["genes"])}
                use = [i for i, g in enumerate(genes) if g in imgenes]
                genes = [genes[i] for i in use]
                mech = mechanism["forecasts"][:, [imids[m] for m in ids]][
                    :, :, [imgenes[g] for g in genes]
                ]
                preds = np.concatenate([preds[:, :, use], mech], axis=0)
                methods.extend(mechanism["methods"].tolist())
        assert len(set(methods)) == len(methods)
        y = np.array(
            [[raw[gene_id[g]][s] for g in genes] for s in screens], dtype=float
        )
        groups = {}
        for cohort, mask in (
            ("primary12", primary),
            ("all14", np.ones(len(rows), dtype=bool)),
        ):
            n = int(mask.sum())
            donor_names = np.array(donors)[mask].tolist()
            rand = np.random.default_rng(seed)
            frequency = np.vstack(
                (np.ones(n), rand.multinomial(n, [1 / n] * n, replicates))
            )
            obs = y[mask]
            labels = tissues[mask]
            all_scores = {}
            by_method = {}
            for name, p in zip(methods, preds):
                x = p[mask].astype(float)
                all_scores[name] = donor_scores(obs, x, labels, frequency)
                by_method[name] = {m: float(v[0]) for m, v in all_scores[name].items()}
                by_method[name]["per_donor_mae"] = dict(
                    zip(donor_names, np.nanmean(abs(obs - x), axis=1).tolist())
                )
            candidates = [
                m
                for m in (
                    "conventional_plus_0.5",
                    "conventional_specialized_0.5",
                    "registered_ensemble",
                    "anchored_433",
                    "specialized_anchor_433",
                    "own_RNA_and_Human2",
                )
                if m in methods
            ]
            strongest = {}
            for focal in candidates:
                other = [m for m in methods if m != focal]
                strongest[focal] = {}
                for metric in ("mae", "specificity", "within_tissue"):
                    # Re-evaluate the best competitor within each paired donor bootstrap replicate.
                    sign = -1.0 if metric == "mae" else 1.0
                    alt = sign * np.stack([all_scores[m][metric] for m in other])
                    best = alt.max(axis=0)
                    d = sign * all_scores[focal][metric] - best
                    strongest[focal][metric] = {
                        "rival": other[int(np.argmax(alt[:, 0]))],
                        "rivals_within_1e_7": [
                            other[i]
                            for i in np.flatnonzero(best[0] - alt[:, 0] <= 1e-7)
                        ],
                        "gain": float(d[0]),
                        "paired_donor_ci95": np.quantile(
                            d[1:], [0.025, 0.975]
                        ).tolist(),
                    }
            coupling = {}
            if "own_RNA_and_Human2" in all_scores:
                for rival in (
                    "own_RNA",
                    "Human2_share",
                    "own_RNA_and_shuffled_share",
                    "unmodified_format_forecast",
                ):
                    coupling[rival] = {}
                    for m in ("mae", "specificity", "within_tissue"):
                        delta = (
                            all_scores["own_RNA_and_Human2"][m] - all_scores[rival][m]
                        ) * (-1.0 if m == "mae" else 1.0)
                        coupling[rival][m] = {
                            "gain": float(delta[0]),
                            "paired_donor_ci95": np.quantile(
                                delta[1:], [0.025, 0.975]
                            ).tolist(),
                        }
            groups[cohort] = dict(
                coupling_comparison=coupling,
                donors=n,
                finite_observations=int(np.isfinite(obs).sum()),
                tissues=dict(Counter(labels.tolist())),
                per_method=by_method,
                strongest_comparison=strongest,
            )
        report["panels"][panel] = dict(
            genes=len(genes), sha256=seal["files"][filename], cohorts=groups
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--released-response-chunks", type=Path)
    opt = parser.parse_args()
    receipt = (
        query_audit(opt.root)
        if opt.released_response_chunks is None
        else study_scores(opt.root, opt.released_response_chunks)
    )
    if opt.released_response_chunks is None:
        receipt["duplicate_input_check"] = duplicate_input_check(opt.root)
    opt.out.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
