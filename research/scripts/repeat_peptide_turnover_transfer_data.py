"""Build the peptide-resolution feature budget from early observations and frozen Munich priors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import prepare as prepare_standard
from repeat_turnover_peptide_sequence import AMINO, amino_features
from repeat_turnover_peptide_trees import forest_predict
from repeat_turnover_sparse_source import save_json, save_npz

SITES = ("padova", "colorado", "colorado_diff")
SOURCE = "2026-12-07-repeat-turnover-multichemistry"
REFERENCE = "2026-12-07-repeat-turnover-prospects/turnover_published_predictor/curated_isoforms/history"


def collapse(archive, allowed, hour):
    if not (0 < hour < 24):
        raise ValueError("Invalid early sampling time")
    tab = pd.DataFrame({k: archive[k] for k in ("gene", "sequence", "old")})
    tab = tab[tab.gene.isin(allowed)]
    if not np.isfinite(tab.old).all():
        raise ValueError("Nonfinite native peptide fraction")
    rows = (
        tab.groupby(["gene", "sequence"], as_index=False)["old"]
        .median()
        .rename(columns={"old": "raw"})
    )
    rows["q6"] = np.clip(rows.raw, 0, 1) ** (6 / hour)
    return rows


def mapped_prior(tab, history):
    old6 = history["old6"]
    old24 = history["old24"]
    genes = history["gene"]
    old_global = float(np.median(old24))
    early_global = float(np.median(old6))
    pair = dict(
        zip(
            zip(genes, history["sequence"], strict=True),
            zip(old6, old24, strict=True),
            strict=True,
        )
    )
    gene = (
        pd.DataFrame({"gene": genes, "old": old24})
        .groupby("gene")
        .old.median()
        .to_dict()
    )
    matched = [
        pair.get((g, s)) for g, s in zip(tab["gene"], tab["sequence"], strict=True)
    ]
    return {
        "matching_sequence_old24": np.array(
            [float(v[1]) if v else old_global for v in matched]
        ),
        "matching_sequence_old6": np.array(
            [float(v[0]) if v else early_global for v in matched]
        ),
        "matching_gene_old24": np.array([gene.get(g, old_global) for g in tab["gene"]]),
        "sequence_observed": np.array([v is not None for v in matched]),
        "gene_observed": np.array([g in gene for g in tab["gene"]]),
    }


def published_predictions(tab, trained):
    from xgboost import Booster

    sequences = tab["sequence"].tolist()
    valid = np.array([bool(s) and set(s) <= set(AMINO) for s in sequences])
    x = np.zeros((len(tab), 20), np.float32)
    x[valid] = amino_features(
        [s for s, keep in zip(sequences, valid, strict=True) if keep]
    )
    transformed = {
        "aac_loss24": x,
        "aac_old24": x,
        "aac_early_old24": np.column_stack([x, tab.q6]).astype(np.float32),
    }
    outputs = {f"aac_{letter}": x[:, i] for i, letter in enumerate(AMINO)}
    outputs["valid_sequence"] = valid.astype(float)
    for name, input_values in transformed.items():
        forest = {
            k.split("__", 1)[1]: v
            for k, v in trained["forest"].items()
            if k.startswith(name + "__")
        }
        projected = forest_predict(forest, input_values)
        model = Booster()
        model.load_model(bytearray(trained["boost"][name + "__ubj"].tobytes()))
        model.set_param({"nthread": 1})
        for method, values in [
            ("forest", projected),
            ("boost", model.inplace_predict(input_values)),
        ]:
            outputs["ptp_" + method + "_" + name] = np.where(valid, values, np.nan)
    return outputs


def assemble(
    observations,
    prior,
    fitted,
    genes,
    anchor,
    physical,
    conditions,
    early,
    hour,
    y,
    old,
):
    """Create the frozen peptide features from physical rows and the original lower-input design."""
    # Exact peptide measurements and the sequence model each retain one vote per
    # backbone per series. Raw channel measurements can be outside [0,1] in D₂O.
    added = mapped_prior(observations, prior) | published_predictions(
        observations, fitted
    )
    obs = pd.concat([observations, pd.DataFrame(added)], axis=1)
    g = obs.groupby(["gene", "physical"], sort=False)
    names = list(added)
    table = g[names].median()
    for cov in ("gene_observed", "sequence_observed", "valid_sequence"):
        table[cov] = g[cov].mean()
    table["backbones"] = g.size()
    table["early_quartile_low"] = g.q6.quantile(0.25)
    table["early_quartile_high"] = g.q6.quantile(0.75)
    table["early_mean"] = g.q6.mean()
    table["early_fraction0"] = g.q6.agg(lambda v: (v == 0).mean())
    table["early_fraction1"] = g.q6.agg(lambda v: (v == 1).mean())
    agg = table.groupby(level="gene").median().reindex(genes)
    g = table.groupby(level="gene")
    dispersion = g.std(ddof=0).reindex(genes).add_prefix("between_series_sd/")
    agg = pd.concat([agg, dispersion], axis=1)
    frac = np.nanmedian(early, axis=1)
    focus = np.column_stack(
        [
            frac,
            frac ** (24 / hour),
            agg.matching_sequence_old24,
            agg.matching_gene_old24,
        ]
    )
    numeric = np.c_[agg.to_numpy(), early]
    numeric = np.c_[np.nan_to_num(numeric, nan=0), ~np.isfinite(numeric)]
    out = {
        "ids": genes,
        "anchor": anchor,
        "y": y,
        "physical": physical,
        "condition": conditions,
        "q": frac,
        "hour": np.array(hour),
        "focus": focus,
        "X": np.c_[old, focus, numeric],
        "peptide_X": np.c_[focus, numeric],
        "measures": agg.columns.to_numpy(str),
        "measured": agg.to_numpy(),
        "early": early,
    }
    return out, agg


def emit(root, site):
    original = root.parent / SOURCE
    if (original / "release.json").exists():
        raise ValueError(
            "Original outcomes were released before this feature projection"
        )
    history = root.parent / REFERENCE
    paths = {k: history / (k + "_trained.npz") for k in ("forest", "boost")}
    paths["history"] = history / "peptide_reference.npz"
    paths["local"] = original / (site + "_local.npz")
    paths["blind"] = original / (site + "_blind.npz")
    checks = {}
    for key, p in paths.items():
        receipt = json.loads(p.with_suffix(".json").read_text())
        field = {
            "history": "training_targets_sha256",
            "local": "out_sha256",
            "blind": "early_panel_sha256",
        }.get(key, "predictor_sha256")
        checks[str(p.relative_to(root.parent))] = digest(p)
        if checks[str(p.relative_to(root.parent))] != receipt[field]:
            raise ValueError("Upstream archive differs")
    with np.load(paths["local"]) as local:
        genes, anchor, physical, conditions, early = (
            local[k] for k in ("gene", "anchor", "physical", "condition", "early")
        )
        hour = float(local["hours"][0])
        late = local["late_cal"]
        if np.isfinite(late[~anchor]).any():
            raise ValueError("A held 24-hour measurement appeared in calibrators")
        y = pd.DataFrame(late).median(axis=1).to_numpy()
    with np.load(paths["history"]) as f:
        prior = {k: f[k] for k in ("gene", "sequence", "old24", "old6")}
    fitted = {}
    for k in ("forest", "boost"):
        with np.load(paths[k]) as f:
            fitted[k] = {n: f[n] for n in f.files if "__" in n}
    states = {"colorado": "normal", "colorado_diff": "differentiate"}
    frames = []
    allowed = set(genes)
    for i, group in enumerate(physical):
        if site == "padova":
            p = (
                root.parent
                / "2026-12-07-repeat-turnover-padova/early"
                / (group + ".npz")
            )
        else:
            p = (
                root.parent
                / "2026-12-07-repeat-turnover-colorado/early"
                / states[site]
                / f"paired_6h_series{i + 1}.npz"
            )
        checks[str(p.relative_to(root.parent))] = digest(p)
        with np.load(p) as raw:
            tab = collapse(raw, allowed, hour)
        reproduced = (
            tab.groupby("gene").raw.median().reindex(genes).clip(0, 1).to_numpy()
        )
        if not np.allclose(reproduced, early[:, i], equal_nan=True, atol=1e-14, rtol=0):
            raise ValueError("Peptide replay differs from the original early fraction")
        tab["physical"] = group
        frames.append(tab)
    observations = pd.concat(frames, ignore_index=True)
    # Original numeric design contains only target-independent historical and
    # early features. Local calibration curves from that run do not enter X.
    conventional = root / "models" / (site + "_features.npz")
    if not conventional.is_file():
        prepare_standard(root, site)
    with np.load(conventional) as z:
        if not np.array_equal(z["ids"], genes) or not np.array_equal(
            z["train"], anchor & np.isfinite(y)
        ):
            raise ValueError("Original predictor row order or role differs")
        old = z["full"]
    out, agg = assemble(
        observations,
        prior,
        fitted,
        genes,
        anchor,
        physical,
        conditions,
        early,
        hour,
        y,
        old,
    )
    dest = root / "models" / (site + "_peptides.npz")
    save_npz(dest, out)
    save_json(
        dest.with_suffix(".json"),
        {
            "site": site,
            "archived_inputs_sha256": checks,
            "original_design_sha256": digest(conventional),
            "matrix_sha256": digest(dest),
            "held": int((~anchor).sum()),
            "measured_calibration": int(np.isfinite(y).sum()),
            "physical_peptides": len(observations),
            "eligible_genes": len(genes),
            "genes_with_exact_munich_peptide": int((agg.sequence_observed > 0).sum()),
            "genes_with_munich_gene": int((agg.gene_observed > 0).sum()),
            "columns": out["X"].shape[1],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site", choices=SITES)
    args = cli.parse_args()
    emit(args.root, args.site)
