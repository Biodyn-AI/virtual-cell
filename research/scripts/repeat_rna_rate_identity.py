"""Separate historical decay measurements from their read-depth and coverage information."""

import numpy as np
from repeat_rna_external_kinetics import RUNS, aligned_reference
from repeat_rna_joint_rate import joint_anchor
from repeat_rna_splicing_issue import SITES, conventional_estimators
from repeat_rna_splicing_model import features, fractions
from repeat_rna_splicing_uncertainty import fold

MODES = (
    "full",
    "metadata",
    "read_coverage",
    "rates_coverage",
    "coverage",
    "none",
    "shuffle_1",
    "shuffle_2",
    "shuffle_3",
    "shuffle_4",
)


def partition(reference, mode):
    if mode not in MODES:
        raise ValueError("Unregistered historical input variant")
    if mode == "full":
        return reference
    output = reference.copy()
    if mode.startswith("shuffle_"):
        # Match on jointly observed sources and on quartiles of their measured
        # read depth. Every receiving assay uses the same permutation for a gene.
        strata = []
        rate_columns = []
        for lab in RUNS:
            counts = reference[lab + "_reads"].to_numpy()
            valid = np.isfinite(reference[lab + "_centered"])
            bins = np.unique(np.quantile(counts[valid], [0.25, 0.5, 0.75]))
            strata.append(
                np.where(valid, np.searchsorted(bins, counts, side="right"), -1)
            )
            rate_columns.extend([lab + "_centered", lab + "_lograte"])
        _, group = np.unique(np.column_stack(strata), axis=0, return_inverse=True)
        perm = np.arange(len(reference))
        rng = np.random.default_rng(59100 + int(mode.split("_")[-1]))
        for g in np.unique(group):
            ids = np.flatnonzero(group == g)
            perm[ids] = rng.permutation(ids)
        output.loc[:, rate_columns] = reference.iloc[perm][rate_columns].to_numpy()
        return output
    for lab in RUNS:
        seen = reference[lab + "_centered"].notna()
        if mode not in ("rates_coverage",):
            output.loc[seen, lab + "_centered"] = 0.0
            output.loc[seen, lab + "_lograte"] = reference.loc[
                seen, lab + "_lograte"
            ].median()
        if mode in ("read_coverage", "rates_coverage", "coverage", "none"):
            output.loc[seen, lab + "_uncertainty_log_kdeg"] = 0.0
        if mode in ("rates_coverage", "coverage", "none"):
            output.loc[seen, lab + "_reads"] = 0.0
            output.loc[seen, lab + "_replicates"] = 1.0
    return output


def enrollment(physical):
    """Assemble the fixed gene split without materializing any held outcomes."""
    if set(physical["train_genes"]) & set(physical["query_genes"]):
        raise ValueError("Calibration and receiving genes overlap")
    combined = {
        "train_" + k: np.concatenate([physical["train_" + k], physical["query_" + k]])
        for k in ("counts", "sites", "genes")
    }
    combined["train_y"] = np.r_[
        physical["train_y"], np.full(len(physical["query_genes"]), np.nan)
    ]
    receiving = np.arange(len(combined["train_y"])) >= len(physical["train_y"])
    return combined, receiving


def forecasts(packet, reference, omit=None, *, enrollment_mask=None):
    c = packet["train_counts"]
    y = packet["train_y"]
    sites = packet["train_sites"]
    genes = packet["train_genes"]
    if enrollment_mask is None:
        if omit not in (0, 1, 2, 3):
            raise ValueError("Calibration fold required")
        held = np.array([fold(g) == omit for g in genes])
    else:
        held = np.asarray(enrollment_mask)
        if (
            held.dtype != bool
            or held.shape != y.shape
            or np.isfinite(y[held]).any()
            or not np.isfinite(y[~held]).all()
        ):
            raise ValueError("Receiving outcomes must be masked")

    fit = ~held
    early, _ = features(c, sites)
    s2 = fractions(c[:, 4:])[1]
    out = {}
    for mode in MODES:
        exposed = partition(reference, mode)
        outside, rates, _, _ = aligned_reference(exposed, genes)
        if mode == "none":
            outside = np.zeros_like(outside)
            rates = np.zeros_like(rates)
        x = np.column_stack([early, outside])
        baseline = np.empty(len(y))
        for site in SITES:
            insite = sites == site
            train = insite & fit
            loss = max(0.0, -np.median(np.log(np.maximum(y[train], 1e-5) / s2[train])))
            baseline[insite] = joint_anchor(
                c[insite], rates[insite], loss, 0.12, 0.5, True
            )
        for stage, anchor in (("direct", np.zeros(len(y))), ("residual", baseline)):
            models = conventional_estimators(fit.sum())
            for key in ("extra_trees", "hist_absolute_error"):
                name = f"{mode}/{stage}/{key}"
                m = models[key].fit(x[fit], (y - anchor)[fit])
                out[name] = np.clip(m.predict(x[held]) + anchor[held], 0, 1)
            out[f"{mode}/{stage}/equal_blend"] = (
                out[f"{mode}/{stage}/extra_trees"]
                + out[f"{mode}/{stage}/hist_absolute_error"]
            ) / 2
    return out, held
