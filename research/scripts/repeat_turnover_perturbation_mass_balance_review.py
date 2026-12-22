"""Descriptive resampling of saved calibration forecasts by genes and protein complexes."""

import json
import sys
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_graph_score import connected
from repeat_turnover_sparse_source import save_json

root = Path(sys.argv[1])
annotation = root.parent / "2026-12-07-repeat-turnover-cambridge-nagoya/complexes.json"
graph = json.loads(annotation.read_text())
output = {
    "draws": 8192,
    "conditional_on": "existing paired calibration measurements and the fitted OOF predictions",
    "annotation_sha256": digest(annotation),
    "sites": {},
}
for site in ("cambridge", "nagoya"):
    prior = root / "checks" / (site + "_effective_clock_forecasts.npz")
    recent = root / "checks" / (site + "_mass_balance_forecasts.npz")
    meas = root / "checks" / (site + "_two_clock_forecasts.npz")
    with np.load(prior) as p, np.load(recent) as n, np.load(meas) as m:
        genes = n["genes"]
        if not (
            np.array_equal(genes, p["genes"]) and np.array_equal(genes, m["genes"])
        ):
            raise ValueError("Mismatched protein identity")
        values = np.c_[p["values"], n["values"]]
        names = ["previous/" + v for v in p["names"]] + list(n["names"])
        loss = abs(values - np.diff(m["observed"], axis=1))
    ix = names.index("all/forest")
    summary = {"sources": {f.name: digest(f) for f in (prior, recent, meas)}}
    for key, blocks in [
        ("gene", genes),
        ("connected_complex", connected(genes, graph)),
    ]:
        units, index = np.unique(blocks, return_inverse=True)
        counts = np.bincount(index)
        sums = np.zeros((len(units), len(names)))
        np.add.at(sums, index, loss - loss[:, ix, None])
        rng = np.random.default_rng(411)
        sampled = np.empty((8192, len(names)))
        for b in range(0, len(sampled), 64):
            w = rng.multinomial(
                len(units), np.full(len(units), 1 / len(units)), size=64
            )
            sampled[b : b + 64] = (w @ sums) / (w @ counts)[:, None]
        alternatives = np.delete(sampled, ix, axis=1).min(axis=1)

        def interval(v):
            return np.quantile(v, [0.025, 0.975]).tolist()

        summary[key] = {
            "blocks": len(units),
            "margin_vs_reselected_field_95": interval(alternatives),
            "margin_vs_same_forest_without_old_loss_95": interval(
                sampled[:, names.index("core/forest")]
            ),
            "margin_vs_reselected_previous_field_95": interval(
                sampled[:, : sum(n.startswith("previous/") for n in names)].min(axis=1)
            ),
            "all_margins_95": {
                name: interval(sampled[:, i]) for i, name in enumerate(names)
            },
        }
    output["sites"][site] = summary
save_json(root / "checks/mass_balance_intervals.json", output)
for site, r in output["sites"].items():
    print(
        site,
        {
            kind: (
                r[kind]["margin_vs_reselected_field_95"],
                r[kind]["margin_vs_same_forest_without_old_loss_95"],
            )
            for kind in ("gene", "connected_complex")
        },
        flush=True,
    )
