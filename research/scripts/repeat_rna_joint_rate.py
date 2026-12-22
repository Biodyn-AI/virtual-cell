"""Estimate latent mature fraction and decay jointly with an independent rate measurement."""

import numpy as np
from repeat_rna_splicing_model import fractions, features
from repeat_rna_splicing_issue import conventional_estimators
from repeat_rna_splicing_uncertainty import fold
from repeat_rna_external_kinetics import aligned_reference


def joint_anchor(c, external, typical_loss, width, power, adjust_level):
    n0 = c[:, 0] + c[:, 1]
    n2 = c[:, 4] + c[:, 5]
    _, s0 = fractions(c[:, :4])
    _, s2 = fractions(c[:, 4:])
    v0 = (1 - s0) / ((n0 + 1) * s0)
    v2 = (1 - s2) / ((n2 + 1) * s2)
    observed = np.log(s0 / s2)
    prior = typical_loss * np.exp(np.clip(power * external, -6, 6))
    posterior = (width**2 * observed + (v0 + v2) * prior) / (width**2 + v0 + v2)
    current = np.log(s2)
    if adjust_level:
        # Given the updated loss, each early clock supplies an independent
        # measurement of the latent two-hour log fraction. Precision weighting
        # gives this conditional mean without double counting the second sample.
        current = current + v2 / (v0 + v2) * (observed - posterior)
    return np.exp(np.clip(current - posterior, -40, 0))


def joint_forecasts(train, query, reference):
    c = train["counts"]
    q = query["counts"]
    sites = train["sites"]
    dst = query["sites"]
    y = train["truth"]
    a, rate, _, _ = aligned_reference(reference, train["genes"])
    b, qr, _, _ = aligned_reference(reference, query["genes"])
    x, old = features(c, sites)
    z, oldq = features(q, dst)
    _, s2 = fractions(c[:, 4:])
    x = np.column_stack([x, a])
    z = np.column_stack([z, b])
    out = {}
    anchors = {
        "direct": (np.zeros(len(c)), np.zeros(len(q))),
        "empirical_exponential": (old, oldq),
    }
    for use_level in (False, True):
        for power in (0.0, 0.5):
            name = ("joint" if use_level else "rate_only") + (
                "_known" if power else "_no_rate_identity"
            )
            tr = np.empty(len(c))
            recv = np.empty(len(q))
            for lab in np.unique(sites):
                fit = sites == lab
                test = dst == lab
                typical = max(0, -np.median(np.log(np.maximum(y[fit], 1e-5) / s2[fit])))
                tr[fit] = joint_anchor(
                    c[fit], rate[fit], typical, 0.12, power, use_level
                )
                recv[test] = joint_anchor(
                    q[test], qr[test], typical, 0.12, power, use_level
                )
            anchors[name] = (tr, recv)
            out["joint/raw/" + name] = recv
    for target, (base, future) in anchors.items():
        fit, recv = x, z
        # A direct model with identical engineered inputs tests whether a
        # mechanistic residual helps beyond merely providing its computed value.
        for expose in (False, True):
            if expose and target in ("direct", "empirical_exponential"):
                continue
            if expose:
                fit, recv = np.column_stack([x, base]), np.column_stack([z, future])
            for role in ("residual", "direct") if expose else ("residual",):
                mode = target + ("_as_input" if expose else "") + "/" + role
                delta = 0 if role == "direct" else base
                offset = 0 if role == "direct" else future
                estimators = conventional_estimators(len(y))
                for kind in ("extra_trees", "hist_absolute_error"):
                    model = estimators[kind].fit(fit, y - delta)
                    out["joint/" + mode + "/" + kind] = np.clip(
                        model.predict(recv) + offset, 0, 1
                    )
                out["joint/" + mode + "/equal_blend"] = (
                    out["joint/" + mode + "/extra_trees"]
                    + out["joint/" + mode + "/hist_absolute_error"]
                ) / 2
    return out


def development(packet, reference, omit):
    ids = np.array([fold(g) for g in packet["train_genes"]])
    fit = ids != omit
    test = ~fit

    def select(mask):
        return {k: packet["train_" + k][mask] for k in ("counts", "sites", "genes")}

    a = select(fit)
    a["truth"] = packet["train_y"][fit]
    return joint_forecasts(a, select(test), reference), test
