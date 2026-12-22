"""Transfer first-day fibroblast RNA forecasts from Giotti to Bar-Joseph at 26–32 h."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from reentry_context import receiver
from reentry_expression import SENTINELS, digest, read_json
from reentry_second_day import forecasts
from score_reentry_expression import geo_table, summarize

FUTURE = np.arange(26., 34., 2.)
PREFIX = np.arange(0., 25., 6.)
SERIES = "E-TABM-263-processed-data-1515487637.txt"
DESIGN = "E-TABM-263.sdrf.txt"


def sample_design(path):
    arms = {"Serum starvation synchronization": "serum",
            "Serum starvation + Thymidine block synchronization": "thymidine", "unsynchronized": "async"}
    design = {}
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            name = row["Scan Name"]
            if name in design:
                raise ValueError("Duplicate array in Bar-Joseph design")
            arm = arms[row["Factor Value [GrowthCondition]"]]
            design[name] = (arm, -1. if arm == "async" else float(row["Factor Value [Time]"]))
    return design


def assay(raw, reference, cutoff):
    samples = sample_design(raw / DESIGN)
    with gzip.open(reference / "hgnc.tsv", "rt") as stream:
        approved = {r["symbol"] for r in csv.DictReader(stream, delimiter="\t") if r["status"] == "Approved"}
    mapped = {r["ID"]: r["Gene symbol"] for r in geo_table(raw / "GPL571.annot.gz") if r["Gene symbol"] in approved}
    output = {arm: defaultdict(list) for arm in ("serum", "thymidine")}
    with (raw / SERIES).open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        names = next(reader)[1:]
        if len(names) != len(set(names)) or set(names) != set(samples) or len(names) != 40:
            raise ValueError("Array metadata do not match expression header")
        if not all(x.endswith(":RMA") for x in next(reader)[1:]):
            raise ValueError("Unexpected normalization")
        clocks = np.r_[-1., np.arange(0., cutoff+1, 2.)]
        arms = {}
        for arm in output:
            groups = [[i+1 for i, name in enumerate(names) if samples[name] == (("async" if t < 0 else arm), t)] for t in clocks]
            if not all(groups):
                raise ValueError("Incomplete study design")
            positions = np.array(sorted(j for indices in groups for j in indices))
            weights = np.array([[float(j in indices)/len(indices) for j in positions] for indices in groups])
            arms[arm] = (positions, weights)
        for row in reader:
            symbol = mapped.get(row[0])
            if symbol is None:
                continue
            for arm, (positions, weights) in arms.items():
                # This executes no conversion or averaging of post-cutoff values.
                obs = np.array([float(row[j]) for j in positions])
                values = weights @ obs
                output[arm][symbol].append(values - values[1])
    return clocks, {arm: {g: np.median(v, axis=0) for g, v in book.items()} for arm, book in output.items()}


def donor_regression(features, targets, penalty):
    return np.linalg.solve(features.T@features + penalty*len(features)*np.eye(features.shape[1]), features.T@targets)


def freeze(raw, reference):
    clock, profiles = assay(raw, reference, 24.)
    tt, training = receiver(reference, "Giotti", last_hour=48., excluded=())["Giotti"]
    genes = sorted(g for g in profiles["serum"].keys() & profiles["thymidine"].keys() & training.keys()
                   if np.isfinite(training[g]).all() and all(np.isfinite(v[g]).all() for v in profiles.values()))
    train = np.stack([training[g] for g in genes])
    train -= train[:, tt==0].copy()
    future = np.stack([np.interp(FUTURE, tt, vals) for vals in train])
    inputs = np.isin(tt, [-1., 6., 12., 18., 24.])
    coefficients = donor_regression(train[:, inputs], future, .01)
    panels = {}
    for arm, book in profiles.items():
        values = np.stack([book[g] for g in genes])
        steady = values[:, 0]
        xx = values[:, np.isin(clock, PREFIX)]
        available = values[:, clock>=0]
        base = forecasts(PREFIX, xx, steady, FUTURE)
        keep = ("wave_24_0.2_1", "anchored_30_0.1_4", "anchored_18_0.2_4", "wave_24_0.1_1")
        forecasts_at_hours = {k: v for k, v in base.items() if not k.startswith(("wave_", "anchored_")) or k in keep}
        rich_clock = clock[clock>=0]
        rich_preds = forecasts(rich_clock, available, steady, FUTURE)
        for name in ("recent_two", "recent_three", "trend", "repeat_day", "relax_6", "wave_24_0.2_1", "anchored_24_0.2_1"):
            forecasts_at_hours["dense_"+name] = rich_preds[name]
        last = xx[:, -1, None]
        increments = future - train[:, tt==24]
        forecasts_at_hours.update(donor_direct=future, donor_increment=last+increments,
                                  donor_half_return=.5*(last+increments+base["relax_6"]),
                                  donor_regression=values[:, np.isin(clock, [-1., 6., 12., 18., 24.])] @ coefficients)
        panels[arm] = {k: v.round(5).tolist() for k, v in forecasts_at_hours.items()}
    return {"genes": genes, "hours": FUTURE.tolist(), "predictions": panels, "donor_coefficients": coefficients.tolist(),
            "sources": {p.name: digest(p) for p in [raw/SERIES, raw/DESIGN, raw/"GPL571.annot.gz", reference/"hgnc.tsv",
                         reference/"dermal-GSE104616_series_matrix.txt.gz", reference/"GPL11532.annot.gz"]}}


def score(raw, reference, lock, expected):
    if digest(lock) != expected:
        raise ValueError("External second-day forecasts changed")
    frozen = read_json(lock)
    for path in (raw/SERIES, raw/DESIGN, raw/"GPL571.annot.gz", reference/"hgnc.tsv"):
        if digest(path) != frozen["sources"][path.name]:
            raise ValueError("Receiving-source version mismatch")
    times, study = assay(raw, reference, 32.)
    genes = frozen["genes"]
    reports = {}
    for arm, observed in study.items():
        truth = np.stack([observed[g][times>24.] for g in genes])
        if not np.isfinite(truth).all() or not np.array_equal(times[times>24.], FUTURE):
            raise ValueError("Missing receiving observation")
        predictions = {k: np.array(v) for k, v in frozen["predictions"][arm].items()}
        reports[arm] = summarize(predictions, truth, genes, {"all": set(genes), "cycle": set(SENTINELS)}, FUTURE)
    return {"forecast_sha256": expected, "results": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "score"))
    for a in ("raw", "giotti", "output"):
        parser.add_argument(a, type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    output = freeze(args.raw, args.giotti) if args.mode == "freeze" else score(args.raw, args.giotti, args.lock, args.expected)
    write_json(args.output, output)
    print(digest(args.output))
