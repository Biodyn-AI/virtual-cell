"""Independent eligibility, raw feature, endpoint and error audits for two imaging transfers."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def readj(p):
    return json.loads(p.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sealed(folder):
    for name, value in readj(folder / "seal.json").items():
        if digest(folder / name) != value:
            raise ValueError(f"Changed sealed file {folder / name}")


def close(x, y):
    if not np.allclose(x, y, rtol=2e-6, atol=2e-6, equal_nan=True):
        raise ValueError("A reconstructed measurement, score, or input differs")


def migration(folder, endpoint):
    d = folder if endpoint == "body" else folder / "nucleus"
    sealed(d)
    source = [
        "Cells_Center_X",
        "Cells_Center_Y",
        "Nuc_Center_X",
        "Nuc_Center_Y",
        "Cells_Area",
        "Nuc_Area",
        "Cells_Eccentricity",
        "Cells_Solidity",
        "Cells_Perimeter",
        "Nuc_Perimeter",
    ]
    if endpoint == "nucleus":
        source = source[2:4] + source[:2] + source[4:]
    observed = readj(d / "scores.json")
    out = {}
    with (
        np.load(d / "inputs.npz") as inputs,
        np.load(d / "forecasts.npz") as f,
        np.load(d / "truth.npz") as truth,
    ):
        assert not any(key in inputs for key in ("y2", "y3"))
        labels = f["methods"].tolist()
        method = labels.index("pathway_coupling")
        others = [
            i
            for i, n in enumerate(labels)
            if n != "pathway_coupling" and not n.startswith("coupled_all_")
        ]
        for lab in (2, 3):
            geom = pd.read_csv(folder / f"geometry_lab{lab}.tsv.gz", sep="\t")
            geom["rep"] = geom.Technical_replicate.str[1:].astype(int)
            geom["treatment"] = (geom.Condition == "T").astype(int)
            cols = ["Person", "Experiment", "rep", "treatment", "Cell_id"]
            tracks = {}
            rawgroups = geom.groupby(cols, sort=False)
            spanning = int((rawgroups.Folder.nunique() > 1).sum())
            fieldmap = geom.groupby(cols[:-1]).Folder.nunique()
            if spanning:
                raise ValueError("A trajectory crosses microscope folders")
            for (p, e, r, c, cell), group in rawgroups:
                group = group.sort_values("Timepoint")
                t = group.Timepoint.to_numpy(int)
                vals = group[source].to_numpy(float)
                assert len(t) == len(set(t))
                available = np.isfinite(vals).all(1)
                tset = {tt: j for j, tt in enumerate(t)}
                # Verify existence of each of the preceding six frames without using frame-to-frame span differences.
                for j, tt in enumerate(t):
                    ix = [tset.get(u, -1) for u in range(tt - 6, tt + 1)]
                    if min(ix) < 0 or not available[ix].all():
                        continue
                    future = [tset.get(u, -1) for u in range(tt + 1, tt + 4)]
                    y = (
                        vals[future[-1], :2] - vals[j, :2]
                        if min(future) >= 0
                        else np.full(2, np.nan)
                    )
                    tracks[(lab, p, e, r, c, cell, tt)] = (vals[ix], y)
                    break
            keys = list(map(tuple, f[f"ids{lab}"]))
            assert set(keys) == set(tracks) and len(keys) == len(tracks)
            assert np.array_equal(
                f[f"ids{lab}"], truth[f"ids{lab}"]
            ) and np.array_equal(f[f"ids{lab}"], inputs[f"ids{lab}"])
            x = np.stack([tracks[k][0] for k in keys])
            y = np.stack([tracks[k][1] for k in keys])
            close(inputs[f"x{lab}"], x)
            close(truth[f"y{lab}"], y)
            el = np.isfinite(y).all(1)
            ids = np.asarray(keys)[el]
            loss = np.linalg.norm(f[f"pred{lab}"][el] - y[el, None, :], axis=2)
            dataframe = pd.DataFrame(loss, columns=labels)
            arrays = [ids[:, k] for k in (1, 2, 4, 3)]
            byfield = dataframe.groupby(arrays).mean()
            bycond = byfield.groupby(level=[0, 1, 2]).mean()
            bybatch = bycond.groupby(level=[0, 1]).mean()
            mean = bybatch.mean().to_numpy()
            save = observed[str(lab)]["errors"]
            close(mean, [save[n] for n in labels])
            # Resample the top-level operators, and then their experiments, instead of treating all nine batches as independent.
            operators = sorted(set(bybatch.index.get_level_values(0)))
            rng = np.random.default_rng(977)
            draws = np.zeros((4000, len(labels)))
            pick = rng.integers(len(operators), size=(len(draws), len(operators)))
            for slot in range(len(operators)):
                for j, o in enumerate(operators):
                    rows = np.flatnonzero(pick[:, slot] == j)
                    sub = bybatch.loc[o].to_numpy()
                    draws[rows] += sub[
                        rng.integers(len(sub), size=(len(rows), len(sub)))
                    ].mean(1) / len(operators)
            out[str(lab)] = dict(
                eligible=len(keys),
                observed=int(el.sum()),
                missing_fraction=float(1 - el.mean()),
                fields=len(byfield),
                operators=len(operators),
                raw_folders_per_scored_field_range=[
                    int(fieldmap.min()),
                    int(fieldmap.max()),
                ],
                tracks_spanning_folders=spanning,
                max_error_mean=float(np.abs(mean - [save[n] for n in labels]).max()),
                best=labels[others[np.argmin(mean[others])]],
                candidate_error=float(mean[method]),
                operator_then_experiment_ci=np.quantile(
                    draws[:, others].min(1) - draws[:, method], [0.025, 0.975]
                ).tolist(),
                reported_batch_ci=observed[str(lab)]["cluster_ci"],
            )
    return out


def raw_target(source, meta, site, plate, features, ids, floor=None):
    name = f"source_{site}__{plate}.parquet"
    filename = source / name
    wells = pd.read_parquet(filename, columns=["Metadata_Well", *features]).set_index(
        "Metadata_Well"
    )
    labels = (
        meta.loc[
            (meta.Metadata_Source == f"source_{site}") & (meta.Metadata_Plate == plate)
        ]
        .set_index("Metadata_Well")
        .reindex(wells.index)
        .Metadata_JCP2022
    )
    well = wells.index.str.extract(r"^([A-Z]+)([0-9]+)$")
    rows = np.array(
        [sum((ord(c) - 64) * 26**i for i, c in enumerate(s[::-1])) - 1 for s in well[0]]
    )
    xy = np.column_stack((rows, well[1].astype(int).to_numpy() - 1)).astype(float)
    xy = 2 * xy / xy.max(0) - 1
    vehicle = (labels == "JCP2022_033924").to_numpy()
    vals = wells.to_numpy(float)
    if floor is not None:
        vals = np.where(np.isfinite(vals), vals, np.nan)
    cv = vals[vehicle]
    center = np.nanmedian(cv, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = np.maximum.reduce(
            [
                1.4826 * np.nanmedian(abs(cv - center), axis=0),
                0.2 * np.nanstd(cv, axis=0),
                1e-8 * np.maximum(1, abs(center)),
            ]
        )
        if floor is not None:
            sc = np.maximum(sc, floor)
        z = (vals - center) / sc
    x, y = xy.T
    design = np.column_stack((x, y, x * y, x * x, y * y))
    design -= design[vehicle].mean(0)
    dv = design[vehicle]
    co = np.linalg.solve(
        dv.T @ dv + 4 * np.eye(5), dv.T @ np.nan_to_num(np.clip(z[vehicle], -3, 3))
    )
    grouped = pd.DataFrame(z - design @ co, index=labels).groupby(level=0).mean()
    return grouped.reindex(ids).to_numpy(), int(vehicle.sum()), digest(filename)


def painting(folder, sites, source):
    sealed(folder)
    scores = readj(folder / "scores.json")
    meta = pd.read_csv(source / "well.csv.gz", dtype=str)
    out = {}
    with (
        np.load(folder / "inputs.npz") as z,
        np.load(folder / "forecasts.npz") as f,
        np.load(folder / "truth.npz") as t,
    ):
        ids = z["ids"]
        anchor = z["anchor"]
        h = lambda n: (
            int(
                hashlib.sha256(("jump-shape-replication-v1/" + n).encode()).hexdigest(),
                16,
            )
            % 3
            == 0
        )
        assert np.array_equal(anchor, [h(v) for v in ids])
        features = t["features"].tolist()
        for s in sites:
            s = str(s)
            assert np.isnan(z["profile" + s][:, ~anchor]).all()
            keys = f["ids" + s]
            assert len(set(keys)) == len(keys) and not set(keys).intersection(
                f["anchors" + s]
            )
            mats = []
            checks = []
            vehicles = []
            ca = t["plates" + s]
            for i, plate in enumerate(ca):
                q, n, sha = raw_target(source, meta, s, plate, features, t["ids"])
                close(q, t["profile" + s][i])
                mats.append(q)
                vehicles.append(n)
                checks.append(sha)
            truth = np.stack(mats)
            use = np.isfinite(z["profile" + s][:, anchor]).any(1).all(1)
            raw = truth[use][:, [int(np.flatnonzero(t["ids"] == v)[0]) for v in keys]]
            keep = np.isfinite(raw).all(axis=(0, 2))
            p = f["values" + s][keep]
            y = raw[:, keep].mean(0)
            labs = f["labels" + s].tolist()
            errors = np.abs(p - y[:, None, :]).mean((0, 2))
            ref = scores[s]["mae"]
            close(errors, [ref[a] for a in labs])
            winners = sorted(zip(errors, labs))
            bad = int((~np.isfinite(truth)).sum())
            out[s] = dict(
                compounds=int(keep.sum()),
                nominated=len(keys),
                calibration=len(f["anchors" + s]),
                physical_plates=int(use.sum()),
                plates_total=len(ca),
                vehicles=[min(vehicles), max(vehicles)],
                nonfinite_target_values=bad,
                all_raw_held_profiles_verified=True,
                raw_projection_hashes=checks,
                all_methods_best=winners[0][1],
                max_score_error=float(np.abs(errors - [ref[n] for n in labs]).max()),
                actual_candidate=float(errors[labs.index("coupled_shape")]),
                reported_joint_ci=scores[s]["joint_compound_batch_ci"],
            )
    return out


def physical_scores(raw, pred, clusters, multiplicity):
    """Rebuild the observed target in each draw, accounting for chemicals on several plates."""
    _, group = np.unique(clusters, return_inverse=True)
    visible = np.isfinite(raw).all(2)
    patterns, which = np.unique(visible.T, axis=0, return_inverse=True)
    scores = np.zeros((len(multiplicity), pred.shape[1]))
    mass = np.zeros(len(scores))
    for k, pattern in enumerate(patterns):
        if not pattern.any():
            continue
        ix = np.flatnonzero(which == k)
        plate = np.flatnonzero(pattern)
        data = raw[plate][:, ix, :]
        q = pred[ix]
        selections = multiplicity[:, group[plate]]
        # Samples with identical multiplicities share a target. Collapse these
        # cases to avoid thousands of redundant comparisons for single-plate chemicals.
        if len(plate) == 1:
            val = np.abs(q - data[0, :, None, :]).mean(2).sum(0)
            w = selections[:, 0]
            scores += w[:, None] * val
            mass += w * len(ix)
            continue
        configurations, code = np.unique(selections, axis=0, return_inverse=True)
        for config, counts in enumerate(configurations):
            if counts.sum() == 0:
                continue
            y = np.average(data, axis=0, weights=counts)
            val = np.abs(q - y[:, None, :]).mean(2).sum(0)
            draws = code == config
            weight = counts.sum() / len(plate)
            scores[draws] += weight * val
            mass[draws] += weight * len(ix)
    return scores / np.maximum(mass[:, None], np.finfo(float).tiny)


def production(folder):
    sealed(folder)
    report = {}
    registry = readj(folder / "registry.json")
    published = readj(folder / "scores.json")
    metadata = pd.read_csv(folder.parent / "source/well.csv.gz", dtype=str)
    plates = pd.read_csv(folder.parent / "source/plate.csv.gz", dtype=str)
    catalogue = metadata.merge(plates, how="left", validate="many_to_one")
    reference = set(
        catalogue.loc[
            catalogue.Metadata_PlateType == "TARGET2", "Metadata_JCP2022"
        ].dropna()
    )
    prior = (
        set(readj(folder.parent / "production/registry.json")["compounds"])
        if folder.name == "nuclear"
        else set()
    )
    assert not set(registry["compounds"]).intersection(reference | prior)
    physical = readj(folder / "source/production_profiles.json")
    with (
        np.load(folder / "inputs.npz") as inp,
        np.load(folder / "truth.npz") as t,
        np.load(folder / "forecasts.npz") as f,
    ):
        assert len(set(registry["compounds"])) == len(registry["compounds"])
        for site, saved in published.items():
            n = str(site)
            allids = f["ids" + n]
            idx = {v: i for i, v in enumerate(t["ids"])}
            held = inp["profile" + n][:, ~inp["anchor"]]
            assert not np.isfinite(held).any() and not set(allids).intersection(
                f["anchors" + n]
            )
            received = t["plates" + n]
            retained = []
            submeta = metadata[
                (metadata.Metadata_Source == "source_" + n)
                & metadata.Metadata_Plate.isin(received)
            ]
            for plate in received:
                name = f"source_{n}__{plate}.parquet"
                df = pd.read_parquet(
                    folder / "source" / name, columns=["Metadata_Well", *t["features"]]
                ).set_index("Metadata_Well")
                vehicle_names = submeta[
                    (submeta.Metadata_Plate == plate)
                    & (submeta.Metadata_JCP2022 == "JCP2022_033924")
                ].Metadata_Well
                v = (
                    df.loc[df.index.intersection(vehicle_names)]
                    .replace([np.inf, -np.inf], np.nan)
                    .to_numpy(float)
                )
                assert len(v) >= 12 and np.isfinite(v).sum(0).min() >= 8
                retained.append(1.4826 * np.nanmedian(abs(v - np.nanmedian(v, 0)), 0))
            mads = np.array(retained)
            floor = 0.25 * np.nanmedian(np.where(mads > 0, mads, np.nan), axis=0)
            held_ids = t["ids"][~t["anchor"]]
            for j, plate in enumerate(received):
                raw_probes, _, hash_value = raw_target(
                    folder / "source",
                    submeta,
                    n,
                    plate,
                    t["features"].tolist(),
                    held_ids,
                    floor,
                )
                close(raw_probes, t["profile" + n][j, ~t["anchor"]])
                declared = next(
                    row["sha256"]
                    for row in physical
                    if row["Metadata_Source"] == "source_" + n
                    and row["Metadata_Plate"] == plate
                )
                assert declared == hash_value
            if "nuclei" + n in inp:
                close(
                    inp["nuclei" + n][:, ~inp["anchor"]],
                    t["profile" + n][:, ~t["anchor"], 8:],
                )
            raw = t["profile" + n][:, [idx[k] for k in allids]]
            pred = f["values" + n]
            raw = raw[:, :, : pred.shape[2]]
            complete = np.isfinite(raw).all(2)
            ok = complete.any(0)
            raw = raw[:, ok]
            pred = pred[ok]
            labels = f["labels" + n].tolist()
            who = labels.index("coupled_shape")
            others = [
                i
                for i, k in enumerate(labels)
                if not k.startswith(("coupled_", "nuclear_coupled_"))
            ]
            record = {}
            for level in ("plates", "batches"):
                tags = t[level + n]
                groups = np.unique(tags)
                m = len(groups)
                rng = np.random.default_rng(1281)
                # The deterministic first draw includes every physical plate once.
                freq = np.vstack(
                    (np.ones(m, int), rng.multinomial(m, np.full(m, 1 / m), size=2000))
                )
                scores = physical_scores(raw, pred, tags, freq)
                close(scores[0], [saved["mae"][k] for k in labels])
                diff = scores[1:, others].min(1) - scores[1:, who]
                record[level] = dict(
                    clusters=m,
                    interval=np.quantile(diff, [0.025, 0.975]).tolist()
                    if m > 1
                    else None,
                    gain=float(scores[0, others].min() - scores[0, who]),
                )
            report[n] = dict(
                nominated=len(allids),
                scored=int(ok.sum()),
                repeat_chemicals=int((complete.sum(0) > 1).sum()),
                score_and_mask_verified=True,
                raw_held_profiles_and_chemical_disjointness_verified=True,
                uncertainty=record,
            )
    return report


def alignments(root):
    reports = {}
    for suite in ("reference", "reserve", "production", "nuclear"):
        store = root / "alignment" / suite
        source = root if suite == "reference" else root / suite
        if not (store / "scores.json").is_file():
            continue
        summaries = readj(store / "scores.json")
        receipt = readj(store / "seal.json")
        result = {}
        assert (
            digest(source / "inputs.npz") == receipt["inputs"]
            and digest(store / "forecasts.npz") == receipt["our_forecasts"]
        )
        with (
            np.load(source / "inputs.npz") as inputs,
            np.load(source / "truth.npz") as t,
            np.load(store / "forecasts.npz") as f,
            np.load(source / "forecasts.npz") as prior,
        ):
            for n, summary in summaries.items():
                np.testing.assert_array_equal(f["ids" + n], prior["ids" + n])
                np.testing.assert_array_equal(f["anchors" + n], prior["anchors" + n])
                x = f["ids" + n]
                index = {v: j for j, v in enumerate(t["ids"])}
                raw = t["profile" + n][:, [index[v] for v in x]]
                if suite == "nuclear":
                    raw = raw[:, :, :8]
                if suite in ("production", "nuclear"):
                    finite = np.isfinite(raw).all(2)
                    use = finite.any(0)
                    raw = np.where(finite[:, :, None], raw, np.nan)[:, use]
                    observed = np.nanmean(raw, 0)
                else:
                    cal = inputs["profile" + n][:, inputs["anchor"]]
                    raw = raw[np.isfinite(cal).any(1).all(1)]
                    use = np.isfinite(raw).all(axis=(0, 2))
                    raw = raw[:, use]
                    observed = raw.mean(0)
                matched = store / f"matched_site{n}.npz"
                assert digest(matched) == summary["matched_arrays_sha256"]
                with np.load(matched) as m:
                    np.testing.assert_array_equal(x[use], m["ids"])
                    close(observed, m["observed"])
                    methods = m["methods"].tolist()
                    pred = m["predictions"].astype(float)
                    for j, k in enumerate(prior["labels" + n]):
                        close(pred[:, methods.index(k)], prior["values" + n][use, j])
                    for j, k in enumerate(f["labels" + n]):
                        close(
                            pred[:, methods.index("alignment/" + k)],
                            f["values" + n][use, j],
                        )
                    mean = abs(pred - observed[:, None]).mean((0, 2))
                    close(mean, [summary["mae"][k] for k in methods])
                    record = dict(
                        methods=len(methods),
                        chemicals=len(observed),
                        anchors=len(f["anchors" + n]),
                        best=methods[np.argmin(mean)],
                        matched_against_original_truth=True,
                    )
                    if suite == "nuclear":
                        who = methods.index("alignment/alignment_stack")
                        # Compare the selected stack against every other prespecified
                        # method, including tuning variants and the original model.
                        others = [j for j in range(len(methods)) if j != who]
                        tags = t["plates" + n]
                        count = len(np.unique(tags))
                        rng = np.random.default_rng(1281)
                        freq = rng.multinomial(
                            count, np.full(count, 1 / count), size=2000
                        )
                        losses = physical_scores(raw, pred, tags, freq)
                        gain = losses[:, others].min(1) - losses[:, who]
                        record.update(
                            alignment_gain_over_all=float(
                                mean[others].min() - mean[who]
                            ),
                            plate_ci_all=np.quantile(gain, [0.025, 0.975]).tolist(),
                            other=methods[others[int(np.argmin(mean[others]))]],
                        )
                    result[n] = record
        reports[suite] = result
    return reports


def main(root, output):
    live = root / "analyses/2026-12-06-repeat-migration"
    shape = root / "analyses/2026-12-06-repeat-painting"
    runs = {k: migration(live, k) for k in ("body", "nucleus")}
    for name, folder, s in [
        ("reference", shape, (5, 6)),
        ("reserve", shape / "reserve", (8, 11)),
    ]:
        if (folder / "scores.json").exists():
            runs[name] = painting(folder, s, shape / "source")
    for name in ("production", "nuclear"):
        if (shape / name / "scores.json").exists():
            runs[name] = production(shape / name)
    runs["alignment"] = alignments(shape)
    output.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    print({k: list(v) for k, v in runs.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("volume", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    main(a.volume, a.output)
