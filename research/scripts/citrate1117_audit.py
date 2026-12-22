"""Independent numerical audit and retrospective comparison with continuous blends."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial import Polynomial
from scripts import citrate1117 as trial
from scripts import citrate1117_predict as endpoint


def response(n, formula):
    c, h, o, si = [Polynomial(freq) for freq in trial.FREQUENCIES]
    x = Polynomial([0, 1])
    other = h ** formula[1] * o ** formula[2] * si ** formula[3]
    return np.stack([(other * c ** (formula[0] - k) * x ** k).coef[:n+1]
                     for k in range(n + 1)], axis=1)


LACTATE = response(3, (11, 25, 3, 2))
MALATE = response(4, (18, 39, 5, 3))
CITRATE = response(6, (20, 39, 6, 3))


def infer(matrix, measurement):
    # Enumerate feasible subsets instead of using the implementation's NNLS.
    best, error = None, float("inf")
    for size in range(1, len(matrix) + 1):
        for subset in combinations(range(len(matrix)), size):
            estimate = np.zeros(len(matrix))
            estimate[list(subset)] = np.linalg.lstsq(matrix[:, subset], measurement, rcond=None)[0]
            residual = np.linalg.norm(matrix @ estimate - measurement)
            if estimate.min() >= 0. and residual < error:
                best, error = estimate, residual
    return best / best.sum()


def independent(x, factor, instrument):
    a, b, m = x[:4], x[4:9], x[9]
    active = (instrument and m >= CITRATE[1:, 0].sum() / CITRATE[:, 0].sum()
              and a[1] > .75 * LACTATE[1, 0] / LACTATE[0, 0] * a[0]
              and b[1] > .75 * MALATE[1, 0] / MALATE[0, 0] * b[0])
    if active:
        a, b = infer(LACTATE, a), infer(MALATE, b)
    left = np.zeros(3)
    for count, value in enumerate(a):
        for dropped in range(3):
            left[count - (dropped < count)] += value / 3
    right = b.copy() * factor
    left[0], right[0] = -left[1:].sum(), -right[1:].sum()
    if -(left[0] + right[0]) < 1.e-12:
        left, right = np.array([-1., 0., 1.]), np.zeros(5)
    origin = np.eye(7)[0]
    linear = np.pad(left, (0, 4)) + np.pad(right, (0, 2))
    basis = np.stack([origin, linear, np.convolve(left, right)])
    if active:
        basis = basis @ CITRATE.T
    # The normalized M+0 constraint is quadratic in the scale.
    poly = basis[:, 0] - (1 - m) * basis.sum(1)
    upper = 1 / max(-left[0], -right[0])
    s = min(r.real for r in Polynomial(poly).roots()
            if abs(r.imag) < 1e-8 and -.00000001 <= r.real <= upper + 1e-8)
    signal = np.array([1., s, s*s]) @ basis
    return signal[1:] / signal.sum()


def optimal(a, b, truth, weights):
    difference = a - b
    keep = difference != 0
    if not keep.any():
        return 0.
    knots = (truth - b)[keep] / difference[keep]
    slopes = (abs(difference) * weights[:, None])[keep]
    order = np.argsort(knots)
    middle = np.searchsorted(np.cumsum(slopes[order]), slopes.sum() / 2)
    return float(np.clip(knots[order[middle]], 0., 1.))


def evaluate(bank, target, weights):
    def loss(p):
        return weights @ abs(p - target) / 2

    prediction = bank["new"]
    old = loss(bank["hybrid1084"])
    singles = {k: loss(v) for k, v in bank.items() if k != "new"}
    pair = min(singles, key=lambda key: singles[key].sum())
    best = exact = singles[pair]
    for a, b in combinations(singles, 2):
        x, y = bank[a], bank[b]
        t = optimal(x, y, target, weights)
        candidate = loss(y + t * (x - y))
        if candidate.sum() < exact.sum():
            pair, exact = [a, t, b], candidate
        for num in range(1, 10):
            trial_loss = loss(y + (num / 10) * (x - y))
            if trial_loss.sum() < best.sum():
                best = trial_loss
    new = loss(prediction)
    return dict(new=new.sum(), grid=best.sum(), continuous=exact.sum(), continuous_pair=pair,
                continuous_gain=1-new.sum()/exact.sum(), versus_old=1-new.sum()/old.sum(),
                change_by_channel_vs_grid=(new-best).tolist(), change_by_channel_vs_old=(new-old).tolist())


def chosen(bank, stats):
    pair = stats["continuous_pair"]
    if isinstance(pair, str):
        return bank[pair]
    a, weight, b = pair
    return bank[b] + weight * (bank[a] - bank[b])


def pooled(programs):
    # One fixed rule can reduce to another rule for experiments without
    # confirmed fragment information. Restore those aliases for this question.
    stack, outcomes, weight, study = [], [], [], []
    for program, (bank, target, weights) in programs.items():
        if "no_instrument" not in bank:
            bank = dict(bank, no_instrument=bank["new"], no_fit=bank["constrained"],
                        mass_and_instrument=bank["mass_only"])
        stack.append(bank)
        outcomes.append(target)
        weight.extend(weights / len(programs))
        study.extend([program] * len(target))
    forecasts = {k: np.vstack([v[k] for v in stack]) for k in stack[0]}
    truth, w = np.vstack(outcomes), np.asarray(weight)
    stats = evaluate(forecasts, truth, w)
    stats["grid_gain"] = 1 - stats["new"] / stats["grid"]
    stats["rival_transfer"] = {}
    for program in programs:
        held = np.array(study) == program
        training = w * ~held
        source = evaluate(forecasts, truth, training / training.sum())
        rival = chosen(forecasts, source)
        loss = np.average(abs(rival - truth).sum(1) / 2, weights=w * held)
        nominee = np.average(abs(forecasts["new"] - truth).sum(1) / 2, weights=w * held)
        stats["rival_transfer"][program] = dict(source_selection=source["continuous_pair"],
                                                held_rival=loss, gain=1-nominee/loss)
    return stats


def replay(folder):
    assert (folder / "scores.json").read_bytes() == Path("results/citrate1117.json").read_bytes()
    scores = json.loads((folder / "scores.json").read_text())
    issued = json.loads((folder / "issued.json").read_text())
    frozen = json.loads((folder / "freeze.json").read_text())
    base = folder.parents[1]
    reserve = base / "2026-12-22-validation-1106"
    fit = trial.source_fit(base)
    output, programs = {}, {}
    for program, summary in scores["programs"].items():
        ids, seen = [], []
        blocks = {}
        for study, (lab, analysis, *_) in trial.STUDIES.items():
            if lab != program:
                continue
            obj, = json.loads((reserve / "citrate" / study / (analysis+".mwtab")).read_bytes())
            ids.extend(r["Sample ID"] for r in obj["SUBJECT_SAMPLE_FACTORS"]
                       if trial.group(study, r["Factors"]))
            for key, (raw, groups) in trial.read(study, reserve, frozen["targets"][study]).items():
                usable, x, y, _ = trial.screen(raw)
                seen.extend(map(tuple, raw[usable, :16]))
                bank, _ = trial.predict(fit, x, lab == "McGill")
                for name, value in bank.items():
                    assert trial.digest_arrays([value]) == issued["studies"][key]["forecasts"][name]
                blocks[key] = (x, y, bank, groups[usable])
        inputs, target = [np.vstack([b[i] for b in blocks.values()]) for i in [0, 1]]
        bank = {name: np.vstack([v[2][name] for v in blocks.values()]) for name in bank}
        flags = program == "McGill"
        independent_rows = np.array([independent(x, fit[2]["ratio"], flags) for x in inputs])
        deployed = np.array([endpoint.predict(x, flags) for x in inputs])
        np.testing.assert_allclose(independent_rows, bank["new"], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(deployed, bank["new"], atol=1e-12, rtol=0.)
        tags = np.concatenate([labels for _, _, _, labels in blocks.values()])
        panels = np.concatenate([[k] * len(v[0]) for k, v in blocks.items()])
        def measure(keep):
            weights = np.zeros(len(tags))
            for panel in np.unique(panels):
                positions = (panels == panel) & keep
                for factor in np.unique(tags[positions]):
                    members = positions & (tags == factor)
                    weights[members] = 1 / (len(blocks) * len(np.unique(tags[positions])) * members.sum())
            return evaluate(bank, target, weights)
        point = measure(np.ones(len(tags), bool))
        weights = np.concatenate([trial.study_weights(v[3]) / len(blocks) for v in blocks.values()])
        programs[program] = bank, target, weights
        benchmark = summary["overall"]
        np.testing.assert_allclose([point["new"], point["grid"]],
                                   [benchmark["mean"][k] for k in ("new", benchmark["best"])], atol=1e-13)
        omitted = [measure((panels != k) | (tags != g)) for k, v in blocks.items() for g in np.unique(v[3])]
        gains = np.array([1-r["new"]/r["grid"] for r in omitted])
        np.testing.assert_allclose([gains.min(), gains.max()], [benchmark["min_gain"], benchmark["max_gain"]])
        point.update(repeated_ids=len(ids)-len(set(ids)), repeated_rows=len(seen)-len(set(seen)),
                     omissions_won=int((gains > 0).sum()), omissions=len(gains),
                     independent_error=abs(independent_rows - bank["new"]).max(),
                     deploy_error=abs(deployed - bank["new"]).max())
        if program == "UCLA":
            shared = [measure(tags != g) for g in np.unique(tags)]
            point["both_panels_omit_shared_treatment"] = sorted(1-r["new"]/r["grid"] for r in shared)
        output[program] = point
    output["pooled"] = pooled(programs)
    return output


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2, allow_nan=False))
