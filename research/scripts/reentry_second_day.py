"""Forecast second-day bulk RNA using the first day and an asynchronous reference."""
import argparse
import csv
import gzip
from itertools import product
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from reentry_context import receiver
from reentry_expression import SENTINELS, digest, read_json
from score_reentry_expression import summarize


def coherence(t, period, spread):
    """Mean phase of a Gaussian distribution of frequencies, aligned at time zero."""
    return np.exp(-.5*(2*np.pi*spread*t/period)**2)


def wave(hours, stock, asynchronous, future, period, spread, ridge):
    def design(times):
        phase = 2*np.pi*times/period
        envelope = coherence(times, period, spread)
        return np.stack([np.cos(phase)*envelope, np.sin(phase)*envelope, 2.**(-times/12.)], axis=1)

    x = design(hours)
    amplitude = np.linalg.solve(x.T @ x + ridge*np.eye(3), x.T @ (stock - asynchronous[:, None]).T)
    prediction = asynchronous[:, None] + amplitude.T @ design(future).T
    last_error = stock[:, -1] - (asynchronous + amplitude.T @ x[-1])
    return {"wave": prediction, "anchored": prediction + last_error[:, None]*2.**(-(future-hours[-1])/12.)}


def forecasts(hours, stock, asynchronous, future):
    last = stock[:, -1, None]
    steady = asynchronous[:, None]
    elapsed = future - hours[-1]
    n = len(future)
    repeat = np.stack([np.interp(np.mod(future, 24.), hours, v) for v in stock])
    # At 48 h the previous day's observation is 24 h, not the quiescent zero.
    repeats_at_endpoint = np.isclose(np.mod(future, 24.), 0) & (future > 24)
    repeat[:, repeats_at_endpoint] = last
    preds = {"constant": np.zeros((len(stock), n)), "asynchronous": np.repeat(steady, n, axis=1),
             "last": np.repeat(last, n, axis=1), "recent_two": np.repeat(stock[:, -2:].mean(axis=1, keepdims=True), n, axis=1),
             "recent_three": np.repeat(stock[:, -3:].mean(axis=1, keepdims=True), n, axis=1),
             "trend": last + np.clip((last-stock[:, -2, None])*elapsed/(hours[-1]-hours[-2]), -1., 1.),
             "repeat_day": repeat, "repeat_half": steady + .5*(repeat-steady)}
    for half in (6., 12., 24.):
        preds[f"relax_{int(half)}"] = steady + (last-steady)*2.**(-elapsed/half)
    prev = stock[:, :-1] - steady
    nex = stock[:, 1:] - steady
    denom = np.sum(prev*prev)
    phi = np.clip(np.sum(prev*nex) / denom, 0., 1.) if denom else 0.
    preds["relax_learned"] = steady + (last-steady)*phi**(elapsed/6.)
    for period, spread, ridge in product((18, 24, 30), (.1, .2, .3), (1, 4)):
        for name, pred in wave(hours, stock, asynchronous, future, period, spread, ridge).items():
            preds[f"{name}_{period}_{spread}_{ridge}"] = pred
    return preds


def freeze(raw, donor):
    times, profiles = receiver(raw, "Giotti", cutoff=24., excluded=())["Giotti"]
    if list(times) != [-1., 0., 6., 12., 18., 24.]:
        raise ValueError("Unexpected first-day design")
    with gzip.open(raw / "hgnc.tsv", "rt") as f:
        approved = {r["symbol"] for r in csv.DictReader(f, delimiter="\t") if r["status"] == "Approved"}
    genes = sorted(g for g, values in profiles.items() if g in approved and np.isfinite(values).all())
    first = np.stack([profiles[g] for g in genes])
    first -= first[:, 1, None].copy()
    stock, asynchronous = first[:, 1:], first[:, 0]
    hours = times[1:]
    development = forecasts(hours[:3], stock[:, :3], asynchronous, hours[3:])
    dev_loss = {k: float(np.mean(abs(v-stock[:, 3:]))) for k, v in development.items()}
    # Prior to 24 h, no earlier daily cycle is observed. Suppress repetition
    # from the eligible learned baseline while keeping it as a day-two comparator.
    selected = {}
    for family, choices in (("selected_wave", [k for k in dev_loss if k.startswith(("wave_", "anchored_"))]),
                             ("selected_simple", [k for k in dev_loss if not k.startswith(("wave_", "anchored_", "repeat_"))])):
        selected[family] = min(choices, key=dev_loss.get)
    future = np.array([30., 36., 42., 48.])
    predictions = forecasts(hours, stock, asynchronous, future)
    # Store each forecast once. Selected methods refer directly to frozen keys.
    weights = read_json(donor)
    return {"genes": genes, "hours": future.tolist(), "selected": selected, "development": dev_loss,
            "panels": {"cycle": list(SENTINELS), "donor": weights["genes"], "native": list(weights["native_rna_log2"])},
            "forecasts": {k: v.round(5).tolist() for k, v in predictions.items()},
            "sources": {p.name: digest(p) for p in (raw / "dermal-GSE104616_series_matrix.txt.gz",
                        raw / "GPL11532.annot.gz", raw / "hgnc.tsv", donor)}}


def score(raw, frozen, expected):
    if digest(frozen) != expected:
        raise ValueError("Day-two forecast seal mismatch")
    lock = read_json(frozen)
    for filename in ("dermal-GSE104616_series_matrix.txt.gz", "GPL11532.annot.gz"):
        if digest(raw / filename) != lock["sources"][filename]:
            raise ValueError("Receiving assay or array mapping changed")
    times, profiles = receiver(raw, "Giotti", last_hour=48., excluded=())["Giotti"]
    future = times[times>24]
    if list(future) != lock["hours"] or np.sum(times==0) != 1:
        raise ValueError("Unexpected second-day clocks")
    kept = [i for i, g in enumerate(lock["genes"]) if g in profiles and np.isfinite(profiles[g]).all()]
    genes = [lock["genes"][i] for i in kept]
    all_obs = np.stack([profiles[g] for g in genes])
    truth = all_obs[:, times>24] - all_obs[:, times==0]
    prediction = {k: np.array(v)[kept] for k, v in lock["forecasts"].items()}
    panels = {k: set(v) for k, v in lock["panels"].items()}
    panels["all"] = set(genes)
    return {"forecast_sha256": expected, "selected": lock["selected"],
            "scores": summarize(prediction, truth, genes, panels, future)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "score"))
    for argument in ("raw", "model", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    payload = freeze(args.raw, args.model) if args.mode == "freeze" else score(args.raw, args.model, args.expected)
    write_json(args.output, payload)
    print(digest(args.output))
