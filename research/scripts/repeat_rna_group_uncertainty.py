"""Estimate early RNA counting uncertainty from physical within-assay groups."""

import numpy as np

from repeat_rna_splicing_model import fractions


def group_statistics(labeled, unlabeled):
    """Estimate a variance ratio for a pooled log fraction across unequal groups."""
    labeled, unlabeled = np.asarray(labeled, float), np.asarray(unlabeled, float)
    if labeled.shape != unlabeled.shape or labeled.ndim != 2 or not labeled.shape[1]:
        raise ValueError("Both pools must have one column per measured group")
    for counts in (labeled, unlabeled):
        if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts % 1):
            raise ValueError("Group counts must be nonnegative whole numbers")
    depth = labeled + unlabeled
    total = depth.sum(axis=1)
    positives = labeled.sum(axis=1)
    weights = depth / np.maximum(total, 1)[:, None]
    concentration = np.square(weights).sum(axis=1)
    effective = np.divide(1, concentration, out=np.zeros_like(total), where=total > 0)

    # Center at the unsmoothed pooled proportion so that identical group fractions
    # yield zero dispersion even when the groups have unequal read depths.
    centered = labeled - weights * positives[:, None]
    observed = np.square(centered).sum(axis=1)
    p = (positives + 0.5) / (total + 1)
    denominator = (1 - concentration) * np.square(positives + 0.5)
    binomial = (1 - p) / ((total + 1) * p)
    raw = np.divide(observed, denominator * binomial, out=np.ones_like(total), where=effective > 1)
    degrees = np.maximum(0, effective - 1)
    ratio = np.clip((degrees * raw + 8) / (degrees + 8), 1, 16)
    return ratio, effective, raw


def updated_anchor(counts, rate, scale, ratios):
    """Advance the previous latent RNA state with the two grouped observation variances."""
    _, s0 = fractions(counts[:, :4])
    _, s2 = fractions(counts[:, 4:])
    ratios = np.asarray(ratios, float)
    if ratios.shape != (len(counts), 2) or not np.isfinite(ratios).all() or np.any(ratios < 1):
        raise ValueError("Both early clocks need finite variance inflation")
    n0 = counts[:, 0] + counts[:, 1]
    n2 = counts[:, 4] + counts[:, 5]
    v0 = (1 - s0) / ((n0 + 1) * s0) * ratios[:, 0]
    v2 = (1 - s2) / ((n2 + 1) * s2) * ratios[:, 1]
    observed = np.log(s0 / s2)
    prior = scale * np.exp(np.clip(0.5 * rate, -6, 6))
    posterior = (0.12**2 * observed + (v0 + v2) * prior) / (0.12**2 + v0 + v2)
    current = np.log(s2) + v2 / (v0 + v2) * (observed - posterior)
    return np.exp(np.clip(current - posterior, -40, 0))


def development(packet, omit, kind):
    from repeat_rna_joint_rate import joint_anchor
    from repeat_rna_splicing_issue import boosted_estimators, conventional_estimators
    from repeat_rna_splicing_uncertainty import fold

    counts, sites, genes, y = [packet[k] for k in ("counts", "sites", "genes", "truth")]
    test = np.array([fold(gene) == omit for gene in genes])
    fit = ~test
    old, revised = np.empty(len(y)), np.empty(len(y))
    second = fractions(counts[:, 4:])[1]
    for site in np.unique(sites):
        site_mask = sites == site
        train = site_mask & fit
        scale = max(0.0, -np.median(np.log(np.maximum(y[train], 1e-5) / second[train])))
        rate = packet["rate"][site_mask]
        old[site_mask] = joint_anchor(counts[site_mask], rate, scale, 0.12, 0.5, True)
        revised[site_mask] = updated_anchor(counts[site_mask], rate, scale, packet["ratio"][site_mask])

    basic = packet["features"]
    grouped = np.column_stack([basic, packet["groups"]])
    full = np.column_stack([grouped, old, revised])
    methods = {}
    if kind == "conventional":
        methods = {"anchor/original": old[test], "anchor/grouped": revised[test]}
        for label, inputs, anchor in (
            ("earlier", basic, old),
            ("revised_anchor_only", basic, revised),
            ("group_inputs_old_anchor", grouped, old),
            ("group_inputs_revised_anchor", grouped, revised),
        ):
            models = conventional_estimators(fit.sum())
            for key in ("extra_trees", "hist_absolute_error"):
                reg = models[key].fit(inputs[fit], (y - anchor)[fit])
                methods[f"{label}/{key}"] = np.clip(reg.predict(inputs[test]) + anchor[test], 0, 1)
            methods[f"{label}/blend"] = (methods[f"{label}/extra_trees"] + methods[f"{label}/hist_absolute_error"]) / 2
    for label, anchor in (("direct", np.zeros(len(y))), ("old", old), ("revised", revised)):
        models = conventional_estimators(fit.sum()) if kind == "conventional" else boosted_estimators()
        for key, reg in models.items():
            reg.fit(full[fit], (y - anchor)[fit])
            methods[f"all/{label}/{key}"] = np.clip(reg.predict(full[test]) + anchor[test], 0, 1)
        if kind == "conventional":
            methods[f"all/{label}/blend"] = (methods[f"all/{label}/extra_trees"] + methods[f"all/{label}/hist_absolute_error"]) / 2
    return methods, test
