"""Predict second-day gold-annotated field counts from previously acquired HeLa lineages."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from division_intervals_ctc import LAST, MOVIES, external_distributions, lineage, truncate
from fucci_division_forecast import fingerprint
from lineage_clock import load, save

CUTOFF = 48  # One frame is half an hour.
HORIZONS = np.array([60, 72, 84, 91])
FLOW_KEYS = ("division", "single_link", "gapped_link", "unlinked", "unknown_end", "multi_link_children", "multi_link_parents")


def census(table, last):
    births, ends = defaultdict(list), defaultdict(set)
    for cell, (start, stop, parent) in table.items():
        if not 0 <= start <= stop <= last or (parent and parent not in table):
            raise ValueError("Invalid track interval or unknown parent")
        births[start].append((cell, parent))
        ends[stop].add(cell)
    counts = np.array([sum(start <= t <= end for start, end, _ in table.values()) for t in range(last + 1)])
    out = {k: np.zeros(last + 1, dtype=int) for k in FLOW_KEYS}
    for t in range(1, last + 1):
        links = Counter()
        for cell, parent in births[t]:
            if parent in ends[t - 1]:
                links[parent] += 1
            elif parent:
                out["gapped_link"][t] += 1
            else:
                out["unlinked"][t] += 1
        out["multi_link_children"][t] = sum(n for n in links.values() if n > 2)
        out["multi_link_parents"][t] = sum(n > 2 for n in links.values())
        out["division"][t] = sum(n == 2 for n in links.values())
        out["single_link"][t] = sum(n == 1 for n in links.values())
        out["unknown_end"][t] = len(ends[t - 1]) - len(links)
    change = out["division"] + out["gapped_link"] + out["unlinked"] - out["unknown_end"]
    change += out["multi_link_children"] - out["multi_link_parents"]
    if not np.array_equal(np.diff(counts), change[1:]):
        raise ValueError("Daily count accounting failed")
    return {"count": counts, **out}


def age_history(table, end):
    details = lineage(table)
    exposed = np.zeros((2, LAST + 2))
    divided = np.zeros_like(exposed)
    present = np.zeros_like(exposed)
    for row in details.values():
        birth = int(row["known_birth"])
        start, stop = row["start"], row["end"]
        if start <= end <= stop:
            present[birth, end - start] += 1
        at_risk = np.arange(start, min(stop + 1, end))
        exposed[birth, at_risk - start] += 1
        if row["event"] is not None and row["event"] <= end:
            divided[birth, row["event"] - 1 - start] += 1
    return exposed, divided, present


def cell_rates(observed, start, end):
    visit = slice(start + 1, end + 1)
    exposure = observed["count"][start:end].sum()
    divisions = observed["division"][visit].sum()
    replacements = observed["single_link"][visit].sum()
    losses = observed["unknown_end"][visit].sum() + replacements
    arrivals = observed["unlinked"][visit].sum() + observed["gapped_link"][visit].sum() + replacements
    losses += observed["multi_link_parents"][visit].sum()
    arrivals += observed["multi_link_children"][visit].sum()
    return divisions / exposure, losses / (exposure - divisions), arrivals / (end - start)


def evolve(initial, probabilities, conditional_exit, arrivals, steps):
    live = initial.copy()
    history = []
    for _ in range(steps):
        divisions = live * probabilities
        surviving = (live - divisions) * (1. - conditional_exit)
        # At a single-link replacement, the observation clock restarts with
        # unknown biological age. The census includes one exit and one entry.
        live = np.zeros_like(live)
        live[:, 1:] = surviving[:, :-1]
        live[:, -1] += surviving[:, -1]
        live[0, 0] = arrivals
        live[1, 0] = 2 * divisions.sum()
        history.append(float(live.sum()))
    return np.array(history)


def stage_risk(distributions, mean_time):
    ages = np.arange(LAST + 2) / 2.
    probabilities = []
    for born in (False, True):
        times = distributions[born]
        lo = np.searchsorted(times, ages, side="right")
        hi = np.searchsorted(times, ages + .5, side="right")
        risk = np.full_like(ages, -np.expm1(-.5 / mean_time))
        np.divide(hi - lo, len(times) - lo, out=risk, where=lo < len(times))
        probabilities.append(risk)
    return np.array(probabilities)


def forecast(donor, prefix, clocks):
    source = census(donor, LAST)
    own = census(prefix, CUTOFF)
    donor_exposed, donor_events, _ = age_history(donor, LAST)
    exposed, events, present = age_history(prefix, CUTOFF)
    n = own["count"]
    elapsed = HORIZONS - CUTOFF
    intervals = elapsed - 1
    predictions = {
        "persistence": np.full(len(HORIZONS), n[-1]),
        "linear": np.maximum(0., n[-1] + elapsed * (n[-1] - n[0]) / CUTOFF),
        "exponential": n[-1] * (n[-1] / n[0]) ** (elapsed / CUTOFF),
        "recent_12h_exponential": n[-1] * (n[-1] / n[24]) ** (elapsed / 24.),
        "donor_ratio": n[-1] * source["count"][HORIZONS] / source["count"][CUTOFF],
    }
    scale = n[-1] / source["count"][CUTOFF]
    for method, view, start, end, entry_scale in (
            ("own_flows", own, 0, CUTOFF, 1.),
            ("donor_full_flows", source, 0, LAST, scale),
            ("donor_day_two_flows", source, CUTOFF, LAST, scale)):
        division, loss, arrival = cell_rates(view, start, end)
        rates = np.full_like(present, division)
        predictions[method] = evolve(present, rates, loss, arrival * entry_scale, elapsed[-1])[intervals]
    _, loss, arrival = cell_rates(own, 0, CUTOFF)
    overall = donor_events.sum() / donor_exposed.sum()
    donor_risk = np.zeros_like(present)
    for age in range(0, present.shape[1], 12):
        group = slice(age, age + 12)
        risk = (donor_events[:, group].sum(1) + 4 * overall) / (donor_exposed[:, group].sum(1) + 4)
        donor_risk[:, group] = risk[:, None]
    predictions["donor_age"] = evolve(present, donor_risk, loss, arrival, elapsed[-1])[intervals]
    parameters = {}
    for name, risk in clocks.items():
        multiplier = float(np.clip(events.sum() / (exposed * risk).sum(), .25, 4.))
        parameters[name] = multiplier
        for calibrated in (False, True):
            probs = np.minimum(1., risk * (multiplier if calibrated else 1.))
            key = name + ("_calibrated" if calibrated else "_raw")
            predictions[key] = evolve(present, probs, loss, arrival, elapsed[-1])[intervals]
    return {"N24": int(n[-1]), "scale": parameters, "first_day_divisions": int(events.sum()),
            "exit_probability_conditional": float(loss), "track_starts_per_frame": float(arrival),
            "forecasts": {k: v.tolist() for k, v in predictions.items()}}


def tables(measurement):
    return {m: {i: (a, b, p) for i, a, b, p in panel["table"]} for m, panel in measurement["movies"].items()}


def freeze(measurement, mat):
    observed = tables(load(measurement))
    distributions, mean_time = external_distributions(mat)
    clocks = {k: stage_risk(v, mean_time) for k, v in distributions.items()}
    return {"measurement_sha256": fingerprint(measurement), "liu_sha256": fingerprint(mat),
            "primary": "Liu_stages_calibrated", "hours": (HORIZONS / 2.).tolist(),
            "fields": {target: forecast(observed[donor], truncate(observed[target], CUTOFF), clocks)
                       for target, donor in zip(MOVIES, MOVIES[::-1])}}


def score(measurement, sealed, expected):
    if fingerprint(sealed) != expected:
        raise ValueError("Field-count forecast changed")
    lock = load(sealed)
    if fingerprint(measurement) != lock["measurement_sha256"]:
        raise ValueError("CTC numerical source changed")
    original = load(measurement)
    tracks = tables(original)
    reports = {}
    for m, field in lock["fields"].items():
        obs = census(tracks[m], LAST)
        mask_ids = defaultdict(set)
        for cell, frame, *_ in original["movies"][m]["features"]:
            mask_ids[frame].add(cell)
        for t in range(LAST + 1):
            visible = {i for i, (start, end, _) in tracks[m].items() if start <= t <= end}
            if visible != mask_ids[t]:
                raise ValueError(f"Gold mask and track identifiers differ in field {m}, frame {t}")
        truth = obs["count"][HORIZONS]
        metrics = {}
        for name, values in field["forecasts"].items():
            metrics[name] = {"mae": float(np.abs(truth - values).mean()),
                             "log2_mae": float(np.abs(np.log2(np.array(values) / truth)).mean())}
        reports[m] = {"observed": truth.tolist(), "first_day_count": obs["count"][[0, CUTOFF]].tolist(),
                      "flows_since_24h": {k: [int(obs[k][CUTOFF+1:t+1].sum()) for t in HORIZONS] for k in FLOW_KEYS},
                      "metrics": metrics}
    return {"forecast_sha256": expected, "hours": lock["hours"], "fields": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "score"))
    for arg in ("measurement", "input", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    payload = freeze(args.measurement, args.input) if args.mode == "freeze" else score(args.measurement, args.input, args.sha)
    save(args.output, payload)
    print(fingerprint(args.output))
