"""Use independent native human RNA half-life measurements as priors for mature RNA decay."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import hashlib

import numpy as np
import pandas as pd
from repeat_rna_splicing_model import fractions, features
from repeat_rna_splicing_issue import conventional_estimators
from repeat_rna_splicing_uncertainty import fold

RUNS = {
    "Yale": ("SRR6262128", "SRR6262129"),
    "Vienna": ("SRR5806774", "SRR5806775", "SRR5806776"),
}
ATLAS = {
    "RateConstants_genes_v1.1.csv": "7a26a45dcc4a6169188ce54fadcac495",
    "FeatureDetails_genes_v1.1.csv": "a4c653c1165de6b04103de40500e9b14",
    "SampleDetails_v1.1.csv": "2bf8272e9c4935e0f82b6d7b68720bbb",
}


def unique_coordinates(annotation, features):
    symbols = defaultdict(list)
    for symbol, gene, chrom, strand, start, end in annotation:
        symbols[symbol].append((gene, chrom, strand, start, end))
    matched = {}
    for row in features[~features.feature_ID.duplicated(keep=False)].itertuples():
        genes = {
            g
            for g, chrom, strand, start, end in symbols.get(row.feature_ID, ())
            if chrom == row.seqnames
            and strand == row.strand
            and max(start, row.start) <= min(end, row.end)
        }
        if len(genes) == 1:
            matched[row.feature_ID] = genes.pop()
    # Do not silently duplicate a rate across multiple identifiers.
    repeated = pd.Series(list(matched.values())).value_counts()
    return {k: g for k, g in matched.items() if repeated[g] == 1}


def load_reference(root, annotation):
    from repeat_erk_pulse_source import digest
    from repeat_rna_splicing_release import ANNOTATION

    if digest(annotation) != ANNOTATION:
        raise ValueError("Different chromosomal reference")
    for f, md in ATLAS.items():
        with (root / f).open("rb") as raw:
            if hashlib.file_digest(raw, "md5").hexdigest() != md:
                raise ValueError("Different atlas deposit")
    ann = []
    with gzip.open(annotation, "rt") as raw:
        for line in raw:
            if line.startswith("#"):
                continue
            columns = line.split("\t")
            if columns[2] != "gene":
                continue
            sym = re.search(r'\bgene_name "([^"]+)"', columns[8])
            gene = re.search(r'\bgene_id "(ENSG[0-9]{11})(?:\.[0-9]+)?"', columns[8])
            if sym and gene:
                ann.append(
                    (
                        sym[1],
                        gene[1],
                        columns[0],
                        columns[6],
                        int(columns[3]),
                        int(columns[4]),
                    )
                )
    features = pd.read_csv(root / "FeatureDetails_genes_v1.1.csv")
    mapping = unique_coordinates(ann, features)
    samples = pd.read_csv(root / "SampleDetails_v1.1.csv").set_index("sample")
    selected = {g: lab for lab, gs in RUNS.items() for g in gs}
    provenance = {}
    for g, lab in selected.items():
        source = json.loads((root / ("half_life_" + g + ".json")).read_text())["record"]
        gsm = source["sample_alias"]
        soft = (root / ("half_life_" + gsm + ".soft")).read_text()
        if (
            source["run_accession"] != g
            or "^SAMPLE = " + gsm not in soft
            or samples.loc[g, "cell_line"] != "K562"
            or ("Yale" if lab == "Yale" else "Molecular Pathology").lower()
            not in soft.lower()
        ):
            raise ValueError("External culture identity differs: " + g)
        if lab == "Vienna" and "K562_DMSO" not in soft:
            raise ValueError("External Vienna culture is not a vehicle control")
        provenance[g] = {
            "institution": lab,
            "sample": gsm,
            "run_metadata": digest(root / ("half_life_" + g + ".json")),
            "sample_metadata": digest(root / ("half_life_" + gsm + ".soft")),
            "label_hours": float(samples.loc[g, "label_time"]),
        }
    frames = []
    for block in pd.read_csv(
        root / "RateConstants_genes_v1.1.csv",
        chunksize=25000,
        usecols=[
            "sample",
            "feature_ID",
            "kdeg",
            "halflife",
            "uncertainty_log_kdeg",
            "reads",
        ],
    ):
        block = block[
            block["sample"].isin(selected)
            & (block.reads >= 20)
            & (block.kdeg > 0)
            & (block.halflife > 0)
        ].copy()
        if block.empty:
            continue
        if not np.allclose(block.kdeg * block.halflife, np.log(2), rtol=1e-5):
            raise ValueError("External rate units differ from inverse hours")
        block["gene"] = block.feature_ID.map(mapping)
        frames.append(block.dropna(subset=["gene"]))
    d = pd.concat(frames, ignore_index=True)
    if d.duplicated(["sample", "gene"]).any():
        raise ValueError("Multiple external rate estimates for one gene and sample")
    d["lograte"] = np.log(d.kdeg)
    d["centered"] = d.lograte - d.groupby("sample").lograte.transform("median")
    d["study"] = d["sample"].map(selected)
    cols = {}
    for lab in RUNS:
        g = d[d.study == lab].groupby("gene")
        for col in ("lograte", "centered", "uncertainty_log_kdeg", "reads"):
            cols[lab + "_" + col] = g[col].median()
        cols[lab + "_replicates"] = g.size()
    return pd.concat(cols, axis=1).sort_index(), {
        "sources": provenance,
        "study_files": {k: digest(root / k) for k in ATLAS},
        "annotation": ANNOTATION,
        "mapped_atlas_features": len(mapping),
        "usable_sample_gene_measurements": len(d),
    }


def aligned_reference(reference, genes):
    view = reference.reindex(genes)
    x = []
    norms = []
    raw = []
    for lab in RUNS:
        centered = view[lab + "_centered"].to_numpy()
        raw.append(view[lab + "_lograte"].to_numpy())
        norms.append(centered)
        seen = np.isfinite(centered)
        for k in ("centered", "lograte", "uncertainty_log_kdeg", "reads", "replicates"):
            full = reference[lab + "_" + k]
            v = (
                view[lab + "_" + k]
                .fillna(full.median() if k != "replicates" else 0)
                .to_numpy()
            )
            x.append(np.log1p(v) if k == "reads" else v)
        x.append(seen)
    centered = np.column_stack(norms)
    rates = np.column_stack(raw)
    num = np.isfinite(centered).sum(axis=1)
    center = np.divide(
        np.nansum(centered, axis=1), num, out=np.zeros(len(num)), where=num > 0
    )
    # A missing donor study's estimate is imputed to its observed public median for the raw-decay competitor.
    fill = np.median([reference[lab + "_lograte"].median() for lab in RUNS])
    rate = np.exp(
        np.divide(
            np.nansum(rates, axis=1), num, out=np.full(len(num), fill), where=num > 0
        )
    )
    return np.column_stack(x), center, rate, num


def anchored_forecast(c, external, median_loss, width, power):
    n0 = c[:, 0] + c[:, 1]
    n2 = c[:, 4] + c[:, 5]
    _, s0 = fractions(c[:, :4])
    _, s2 = fractions(c[:, 4:])
    v0 = (1 - s0) / ((n0 + 1) * s0)
    v2 = (1 - s2) / ((n2 + 1) * s2)
    gain = (v0 + v2) / (width**2 + v0 + v2)
    measured = np.log(s2 / s0)
    # The historic studies supply relative rate ordering; the current assay sets the typical two-hour loss.
    expected = -median_loss * np.exp(np.clip(power * external, -6, 6))
    delta = (1 - gain) * measured + gain * expected
    return np.clip(s2 * np.exp(np.clip(delta, -30, 3)), 0, 1)


def inner_baselines(c, later, sites, folds, outer, fit_model=None):
    from repeat_rna_splicing_uncertainty import mixture_predict

    if fit_model is None:
        fit_model = mixture_predict
    out = np.full(len(c), np.nan)
    for site in np.unique(sites):
        for inner in sorted(set(folds) - {outer}):
            tr = (sites == site) & (folds != inner) & (folds != outer)
            q = (sites == site) & (folds == inner)
            out[q] = fit_model(c[tr], later[tr], c[q], True, 4, True)
    return out


def external_calibration(packet, reference, baseline, outer_fold):
    c = packet["train_counts"]
    sites = packet["train_sites"]
    genes = packet["train_genes"]
    y = packet["train_y"]
    x, exp = features(c, sites)
    _, s2 = fractions(c[:, 4:])
    outside, ref, rates, coverage = aligned_reference(reference, genes)
    fold_ids = np.array([fold(g) for g in genes])
    out = {"external/raw_published_decay": s2 * np.exp(-2 * rates)}
    full = np.column_stack([x, outside])
    for omit in (outer_fold,):
        fit = fold_ids != omit
        test = ~fit
        for site in np.unique(sites):
            train = fit & (sites == site)
            recv = test & (sites == site)
            loss = max(0, -np.median(np.log(np.maximum(y[train], 1e-5) / s2[train])))
            for width in (0.06, 0.12, 0.24):
                for power in (0.0, 0.5, 1.0):
                    name = f"external/anchored_{width}_{power}"
                    out.setdefault(name, np.full(len(y), np.nan))[recv] = (
                        anchored_forecast(c[recv], ref[recv], loss, width, power)
                    )
        anchor = out["external/anchored_0.12_0.5"][test]
        tr_anchor = np.empty(fit.sum())
        for site in np.unique(sites):
            local = sites[fit] == site
            train = fit & (sites == site)
            loss = max(0, -np.median(np.log(np.maximum(y[train], 1e-5) / s2[train])))
            tr_anchor[local] = anchored_forecast(c[train], ref[train], loss, 0.12, 0.5)
        for mode, dependent, offset in (
            ("direct", y[fit], 0),
            ("exponential_residual", y[fit] - exp[fit], exp[test]),
            ("physical_residual", y[fit] - tr_anchor, anchor),
        ):
            for name, m in conventional_estimators(fit.sum()).items():
                out.setdefault(
                    "external/" + mode + "/" + name, np.full(len(y), np.nan)
                )[test] = np.clip(
                    m.fit(full[fit], dependent).predict(full[test]) + offset, 0, 1
                )
        # Compare actual and shuffled rate identities using the same fixed adjustment
        # and identical out-of-fold base predictions. Joint shuffling retains the correlation of the two historical labs.
        unique = np.unique(genes)
        permuted = np.random.default_rng(5356).permutation(unique)
        lookup = dict(zip(unique, permuted))
        _, shuffled, _, _ = aligned_reference(reference, [lookup[g] for g in genes])
        nested = inner_baselines(c, packet["later"], sites, fold_ids, omit)
        for site in np.unique(sites):
            tr = fit & (sites == site)
            q = test & (sites == site)
            # Fit the one-dimensional correction strictly on disjoint genes' out-of-fold base forecasts.
            for name, signal in (
                ("mapped", ref),
                ("shuffled", shuffled),
                ("no_external", np.zeros(len(ref))),
            ):
                grid = np.linspace(-0.20, 0.20, 81)
                adjust = np.clip(nested[tr, None] - grid * signal[tr, None], 0, 1)
                strength = grid[np.abs(adjust - y[tr, None]).mean(axis=0).argmin()]
                out.setdefault(
                    "external/uncertainty_correction_" + name, np.full(len(y), np.nan)
                )[q] = np.clip(baseline[q] - strength * signal[q], 0, 1)
    if any(not np.isfinite(v[fold_ids == outer_fold]).all() for v in out.values()):
        raise ValueError("Incomplete external-rate forecast")
    return out, coverage


if __name__ == "__main__":
    from repeat_erk_pulse_source import digest
    from repeat_dry_mass_score import immutable

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("annotation", type=Path)
    args = cli.parse_args()
    ref, info = load_reference(args.source, args.annotation)
    path = args.root / "repro/external_native_rates.csv.gz"
    ref.to_csv(path, index_label="gene", compression={"method": "gzip", "mtime": 0})
    immutable(
        args.root / "repro/external_rate_registry.json",
        {
            **info,
            "rates": digest(path),
            "genes": len(ref),
            "plan": digest(args.root / "repro/calibration_prior_plan.md"),
        },
    )
    print(info["usable_sample_gene_measurements"], len(ref), flush=True)
