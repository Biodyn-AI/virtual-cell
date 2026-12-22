"""Combine the matched channel and time-aware rivals on identical held proteins."""

import numpy as np
from repeat_turnover_censoring import TASKS, NOMINEE


def joined(root, site, ids, names, pred):
    bank = dict(zip(names, pred.T))
    with np.load(root / "features" / f"{site}.npz") as z:
        anchors = z["ids"][z["fit"]]
    for task in TASKS:
        with np.load(root / "censoring" / f"{site}_{task}.npz") as b:
            labels = b["names"].tolist()
            if (
                not np.array_equal(ids, b["ids"])
                or not np.array_equal(anchors, b["anchors"])
                or set(labels) & set(bank)
                or len(labels) != len(set(labels))
                or not np.isfinite(b["values"]).all()
                or b["values"].shape != (len(ids), len(labels))
            ):
                raise ValueError(f"Invalid censored-protein bank at {site} {task}")
            bank.update(zip(labels, b["values"].T))
    direct, other, residual = [
        bank["censoring/" + k]
        for k in (
            "tabicl/direct/median",
            "tabdpt/direct/median",
            "tabicl/residual/median",
        )
    ]
    bank["censoring/public_average"] = (direct + other) / 2
    bank[NOMINEE] = (direct + other + residual) / 3
    return list(bank), np.column_stack(list(bank.values()))


def dependencies(root, site):
    return [root / "censoring" / f"{site}_{k}.npz" for k in ("features", *TASKS)]


def external_report(root, site, ids, names, pred, obs, annotation, nominee, draws):
    from repeat_turnover_censoring import gene_order
    from repeat_turnover_timed_score import assess

    labels, est = joined(root, site, ids, names, pred)
    report = {}
    for tag, model, alpha in [
        ("censoring", NOMINEE, 0.05 / (18 * 19)),
        ("time_aware_in_expanded_field", nominee, 0.05 / (16 * 17)),
    ]:
        r = assess(labels, est, obs, ids, annotation, model, draws, alpha)
        if (
            "uncertainty" in r
            and min(x["lower"] for x in r["uncertainty"].values()) > 0
            and draws < 30000
        ):
            r = assess(labels, est, obs, ids, annotation, model, 30000, alpha)
        report[tag] = r
    with np.load(root / f"{site}_blind.npz") as early:
        order = gene_order(early["gene"], ids)
        # Include only physical samples with a measured peptide-support field.
        counts = early["searched_peptides"][order]
        n = np.nanmax(counts, axis=1)
    for desc, mask in [
        ("two_or_fewer_searched_peptides", n <= 2),
        ("three_or_more_searched_peptides", n >= 3),
    ]:
        report[desc] = assess(
            labels,
            est[mask],
            obs[mask],
            ids[mask],
            annotation,
            NOMINEE,
            draws,
            0.05 / (18 * 19),
        )
    return report
