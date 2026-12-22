"""Separate donor choice, reporter level, reporter velocity and time since activation."""

import argparse
from pathlib import Path

import numpy as np

from cycle_transfer import NEW_AGES, OLD_AGES, bootstrap, summarize
from cycle_transfer_calibration import CAL_AGES, CAL_H, donor_fit, min_rows
from cycle_transfer_damage import TRAIN_AGES, fit_time, histories, predict_time
from lineage_clock import load, save
from mammary_clock_external import FILES

MODES = ("age", "current", "history", "onset", "cdk")


def fits(pool, method):
    return {m: method(pool, m) for m in MODES}


def run(raw, results):
    reference = load(results / "cycle_transfer_scores.json.gz")
    min_cells = load(results / "cycle_transfer_frozen.json.gz")["min_cells"]
    min_fits = fits(min_rows(min_cells, OLD_AGES), donor_fit)
    arora = {}
    all_fits = {}
    for tissue, prefix in (("mammary", ""), ("retinal", "retinal_")):
        expected = load(results / ("mammary_clock_external_" + prefix + "observed.json.gz"))["source_sha256"]
        rows = histories(raw, tissue == "retinal", expected, CAL_AGES)
        arora[tissue] = rows
        train = [r for r in rows if r["age"] in TRAIN_AGES]
        all_fits[tissue] = {
            "all": fits(train, fit_time),
            **{group: fits([r for r in train if r["group"] != group], fit_time) for group in FILES},
        }
    output = {}
    for tissue, other in (("mammary", "retinal"), ("retinal", "mammary")):
        out = {}
        for grid, ages, horizons in (
            ("new", NEW_AGES, (6,)),
            ("previous", OLD_AGES, (6,)),
            ("extra", CAL_AGES, CAL_H),
        ):
            cells = [r for r in arora[tissue] if r["age"] in ages]
            pp = {}
            for mode in MODES:
                for name, fit in (("Min", min_fits[mode]), ("opposite", all_fits[other]["all"][mode])):
                    pp[name + "_" + mode] = predict_time(cells, fit, horizons)
                local = np.empty((len(cells), len(horizons)))
                for g in FILES:
                    ids = [i for i, r in enumerate(cells) if r["group"] == g]
                    local[ids] = predict_time([cells[i] for i in ids], all_fits[tissue][g][mode], horizons)
                pp["local_" + mode] = local
            out[grid] = {}
            for j, h in enumerate(horizons):
                old = (
                    {}
                    if grid == "extra"
                    else {(r["id"], r["age"]): r for r in reference["Arora"][tissue][grid][str(h)]["rows"]}
                )
                published = {}
                if grid == "previous":
                    prefix = "retinal_" if tissue == "retinal" else ""
                    scores = load(results / ("mammary_clock_external_" + prefix + "neighbors.json.gz"))[
                        "predictions"
                    ]
                    published = {(r["id"], r["age"]): r["witnessed_neighbor_level"] for r in scores}
                rr = []
                for i, c in enumerate(cells):
                    p = {k: float(v[i, j]) for k, v in pp.items()}
                    if old:
                        p.update(old[c["id"], c["age"]]["p"])
                    if published:
                        p["historical_completed_neighbors"] = published[c["id"], c["age"]]
                    rr.append(dict(id=c["id"], group=c["group"], event=bool(c["end"] <= c["age"] + h), p=p))
                pairs = [(k + "_cdk", k + "_history") for k in ("Min", "opposite", "local")]
                if old:
                    for a in ("Min_complete_phase", "opposite_cdk", "external_phase_0.7"):
                        pairs.extend(
                            [
                                (a, b)
                                for b in (
                                    "local_other_groups_age",
                                    "frozen_Min_velocity",
                                    "Min_complete_neighbors",
                                )
                            ]
                        )
                if published:
                    pairs.extend(
                        [
                            (a, "historical_completed_neighbors")
                            for a in ("Min_complete_phase", "opposite_cdk")
                        ]
                    )
                out[grid][str(h)] = dict(
                    n=len(rr),
                    scores=summarize(rr),
                    intervals={a + "_over_" + b: bootstrap(rr, a, b) for a, b in pairs},
                )
        output[tissue] = out
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "results", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    save(a.out, run(a.raw, a.results))
