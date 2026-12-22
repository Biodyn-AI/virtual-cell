"""Forecast division from observed G1/S and S/G2 transitions with donor stage durations."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize_scalar
from scipy.special import gammaincc, gammainccinv
from scipy.stats import gamma

LANDMARKS = (12, 18)
DRAWS = 8192


def prefix(stages, clock):
    transitions = np.cumsum(stages, axis=1)
    return np.where(transitions <= clock, transitions, -1.)


def chao_cycles(path):
    from fit_pip3_a66_transfer import workbook_cells
    cells = workbook_cells(path, "RPE")
    if [cells[f"{c}1"] for c in "DEFGH"] != ["birth", "S starts", "S end", "M starts", "cytokinesis"]:
        raise ValueError("Unexpected Chao workbook")
    intervals = []
    for row in range(2, 272):
        boundaries = [cells.get(f"{c}{row}") for c in "DEFH"]
        if not all(isinstance(v, (int, float)) for v in boundaries):
            continue
        stages = np.diff(boundaries) / 6.
        if min(stages) > 0:
            intervals.append(stages)
    if len(intervals) < 100:
        raise ValueError("Insufficient fully annotated Chao cycles")
    return np.array(intervals)


def liu_cycles(path):
    source = loadmat(path, simplify_cells=True)
    for line in ("RPE", "HeLa"):
        tab = source["Output_" + line]
        expected = ["G1 length (hour)", "S length (hour)", "G2 length (hour)",
                    "nonG1 length (hour)", "Cell cycle length (hour)"]
        if tab[0, 4:].tolist() != expected:
            raise ValueError("Unexpected Liu table headings")
        numbers = np.array(tab[1:, 4:], dtype=float)
        partial = numbers[:, :3]
        eligible = (partial > 0).all(axis=1) & np.isfinite(numbers[:, 4])
        eligible &= np.isclose(partial.sum(axis=1), numbers[:, 4], atol=1.e-6)
        yield line, np.flatnonzero(eligible), partial[eligible], len(numbers)


def erlang(values):
    # For fixed integer shape the maximum-likelihood scale is mean / shape.
    shapes = np.arange(1, 501)
    scales = np.mean(values) / shapes
    ll = gamma.logpdf(np.asarray(values)[:, None], shapes, scale=scales).sum(axis=0)
    best = np.argmax(ll)
    return int(shapes[best]), float(scales[best])


def calibrate(history, clock, fits):
    scales = []
    for stage in (0, 1):
        starts = np.zeros(len(history)) if stage == 0 else history[:, stage - 1]
        mask = (starts >= 0) & (starts < clock)
        finished = history[mask, stage] >= 0
        times = np.where(finished, history[mask, stage], clock) - starts[mask]
        shape, scale = fits[stage]

        def loss(log_factor):
            rate = scale * np.exp(log_factor)
            complete = gamma.logpdf(times[finished], shape, scale=rate).sum()
            censored = gamma.logsf(times[~finished], shape, scale=rate).sum()
            return -complete - censored + 2 * shape * log_factor ** 2

        fit = minimize_scalar(loss, method="bounded", bounds=(-np.log(4.), np.log(4.)))
        scales.append(float(np.exp(fit.x)))
    return np.array([*scales, 1.])


def gamma_excess(elapsed, fit, rng):
    shape, scale = fit
    sf = max(gammaincc(shape, elapsed / scale), 1.e-250)
    return np.maximum(0., scale * gammainccinv(shape, sf * rng.uniform(1.e-12, 1., DRAWS)) - elapsed)


def empirical_remaining(donor, stage, elapsed, rng):
    if elapsed < 0:
        raise ValueError("Elapsed time must be nonnegative")
    longer = donor[donor[:, stage] > elapsed, stage]
    # Past the longest available duration use a fitted parametric residual tail.
    remaining = (rng.choice(longer, DRAWS) - elapsed if len(longer)
                 else gamma_excess(elapsed, erlang(donor[:, stage]), rng))
    for j in range(stage + 1, 3):
        remaining += rng.choice(donor[:, j], DRAWS)
    return remaining


def at_landmark(donor, history, clock, horizon):
    fits = [erlang(donor[:, j]) for j in range(3)]
    factors = calibrate(history, clock, fits)
    eligible = np.flatnonzero(history[:, 2] < 0)
    outputs = {}
    for prefix_name, scale in (("donor", np.ones(3)), ("adapted", factors)):
        stages = donor * scale
        durations = np.cumsum(stages, axis=1)
        past = prefix(stages, clock)
        phase_at = (past >= 0).sum(axis=1)
        empirical_cache = {}
        for i in eligible:
            transitions = history[i][history[i] >= 0]
            stage = len(transitions)
            elapsed = clock - (transitions[-1] if stage else 0)
            key = tuple(transitions)
            if key not in empirical_cache:
                rng = np.random.default_rng(716)
                independent = empirical_remaining(stages, stage, elapsed, rng)
                waiting = gamma_excess(elapsed, (fits[stage][0], fits[stage][1] * scale[stage]), rng)
                for j in range(stage + 1, 3):
                    waiting += rng.gamma(fits[j][0], fits[j][1] * scale[j], DRAWS)
                active = durations[:, 2] > clock
                nearest = np.flatnonzero(phase_at == stage)
                if len(nearest):
                    # Previous transition times determine both current stage residence and past durations.
                    distances = np.linalg.norm(durations[nearest, :stage] - transitions, axis=1)
                    nth = min(24, len(nearest) - 1)
                    nearest = nearest[distances <= np.partition(distances, nth)[nth]]
                age = durations[active, 2] - clock
                if not age.size:
                    age = gamma_excess(clock, erlang(durations[:, 2]), rng)
                empirical = durations[nearest, 2] - clock if len(nearest) else independent
                phase_mean = max(0., stages.mean(axis=0)[stage] - elapsed) + sum(stages.mean(axis=0)[stage + 1:])
                models = {"independent_empirical": independent, "independent_Erlang": waiting,
                          "age_only": age, "nearest_intact": empirical, "mean_stage_clock": np.array([phase_mean])}
                empirical_cache[key] = {k: [float(np.median(v)), float(np.mean(v <= horizon))] for k, v in models.items()}
            for name, val in empirical_cache[key].items():
                outputs.setdefault(prefix_name + "_" + name, []).append(val)
    return {"factors": factors.tolist(), "indices": eligible.tolist(), "outputs": outputs}


def write_json(path, d):
    raw = json.dumps(d, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prefix")
    p.add_argument("liu", type=Path)
    p.add_argument("output", type=Path)
    f = sub.add_parser("forecast")
    for name in ("chao", "prefix", "output"):
        f.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.mode == "prefix":
        records = {}
        for line, idx, phases, n in liu_cycles(args.liu):
            records[line] = {"total_rows": n, "ids": idx.tolist(),
                             "prefixes": {str(t): prefix(phases, t).tolist() for t in LANDMARKS}}
        write_json(args.output, records)
    else:
        donor = chao_cycles(args.chao)
        panels = json.loads(gzip.decompress(args.prefix.read_bytes()))
        forecasts = {}
        for key, v in panels.items():
            forecasts[key] = {t: at_landmark(donor, np.array(past), int(t), 6.) for t, past in v["prefixes"].items()}
            for row in forecasts[key].values():
                row["ids"] = np.array(v["ids"])[row.pop("indices")].tolist()
        write_json(args.output, {"forecasts": forecasts, "donor_cycles": len(donor), "hours_ahead": 6,
                                 "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                   for p in (args.chao, args.prefix)}})
        print(hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
