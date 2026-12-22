"""Issue the frozen RNA decay forecasts with independent Yale and Vienna measurements."""
import numpy as np
from repeat_rna_external_kinetics import aligned_reference
from repeat_rna_joint_rate import joint_anchor, joint_forecasts
from repeat_rna_splicing_model import fractions, features
from repeat_rna_splicing_issue import SITES, conventional_estimators, boosted_estimators

NOMINEE = "joint/joint_known/residual/equal_blend"
PUBLIC = ("tabdpt","tabicl","kumo_small","kumo_medium","kumo_large")


def reference_design(packet, reference):
    """The two assay-specific loss scales come exclusively from calibration genes."""
    design = {"train_y": packet["train_y"]}
    _, train_s2 = fractions(packet["train_counts"][:, 4:])
    scale = {}
    for site in SITES:
        fit = packet["train_sites"] == site
        if not fit.any():
            raise ValueError("Both calibration sites are required")
        scale[site] = max(0., -np.median(np.log(np.maximum(packet["train_y"][fit], 1e-5) / train_s2[fit])))
    for role in ("train", "query"):
        counts, sites, genes = (packet[role + "_" + k] for k in ("counts","sites","genes"))
        x, _ = features(counts, sites)
        outside, center, rates, coverage = aligned_reference(reference, genes)
        anchor = np.empty(len(sites))
        if not set(sites) <= set(SITES):
            raise ValueError("Unknown experiment in sites")
        for site in SITES:
            rows = sites == site
            anchor[rows] = joint_anchor(counts[rows], center[rows], scale[site], 0.12, 0.5, True)
        design[role + "_sites"] = sites
        design[role + "_X"] = np.column_stack([x, outside, anchor])
        design[role + "_anchor"] = anchor
        design[role + "_coverage"] = coverage
        if role == "query":
            design["published"] = fractions(counts[:, 4:])[1] * np.exp(-2 * rates)
    return design


def groups(design):
    train, query = design["train_sites"], design["query_sites"]
    if set(train) != set(SITES) or set(query) != set(SITES):
        raise ValueError("Both registered sites must be represented")
    yield "pooled", np.ones(len(train), bool), np.ones(len(query), bool)
    for site in SITES:
        yield site, train == site, query == site


def target_modes(design, fit, query):
    yield "direct", design["train_y"][fit], 0.
    yield "residual", design["train_y"][fit] - design["train_anchor"][fit], design["query_anchor"][query]


def learners(design, factory):
    forecasts = {}
    n = len(design["query_sites"])
    for site, fit, query in groups(design):
        scope = "pooled" if site == "pooled" else "site"
        for mode, target, offset in target_modes(design, fit, query):
            for name, model in factory(fit.sum()).items():
                model.fit(design["train_X"][fit], target)
                key = f"reference/{scope}/{mode}/{name}"
                forecasts.setdefault(key, np.full(n, np.nan))[query] = np.clip(model.predict(design["query_X"][query]) + offset, 0, 1)
    return forecasts


def forecast(packet, reference, kind):
    if kind == "joint":
        def subset(role):
            return {k: packet[role + "_" + k] for k in ("sites", "counts", "genes")}
        train = subset("train")
        train["truth"] = packet["train_y"]
        pred = joint_forecasts(train, subset("query"), reference)
        pred["reference/raw_published_decay"] = reference_design(packet, reference)["published"]
        return pred
    if kind == "conventional":
        return learners(reference_design(packet, reference), conventional_estimators)
    if kind == "boosted":
        return learners(reference_design(packet, reference), lambda count: boosted_estimators())
    raise ValueError("Unknown RNA competitor")
