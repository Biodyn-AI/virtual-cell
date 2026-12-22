"""Fit a common development stack and score its frozen NCI combination forecasts."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from repeat_matrix_score import draw_scores, pair_weights
from repeat_nci_combination_fits import historical_context

SITES = ("FF", "FG")
HEADS = ("adaptive", "physical", "direct", "nci", "activity_growth")
BOOSTERS = ("cat", "hist", "light", "xgb")
BASES = ("direct", "physical", "nci", "activity_growth")
LEARNERS = [f"{family}_{base}" for family in BOOSTERS for base in BASES]
NEURAL = ["neural_"+head for head in HEADS]
NOMINEE = "common_stack"


def stack_weights(frames, names):
    """Fit one nonnegative unit-sum mixture with equal site and unordered-pair weight."""
    designs = []
    for bank, truth, pairs in frames:
        wt = pair_weights(pairs).astype(float)
        normalization = wt @ np.abs(truth - bank["nci"])
        if normalization <= 0:
            raise ValueError("The reference error must be positive")
        x = np.column_stack([bank[name] for name in names])
        designs.append((x, truth, wt / (len(frames)*normalization)))

    def evaluate(weights):
        # The smooth width is one hundredth of a growth point.
        value = .00025 * (weights @ weights)
        gradient = .00050 * weights
        for x, truth, wt in designs:
            delta = x @ weights - truth
            smooth = np.sqrt(delta**2 + .01**2)
            value += smooth @ wt
            gradient += x.T @ (wt * delta / smooth)
        return value, gradient

    initial = np.full(len(names), 1 / len(names))
    fit = minimize(evaluate, initial, jac=True, method="SLSQP",
                   bounds=[(0., 1.)]*len(names),
                   constraints={"type": "eq", "fun": lambda w: w.sum()-1.,
                                "jac": lambda w: np.ones_like(w)},
                   options={"ftol": 1.e-11, "maxiter": 500})
    if not fit.success or not np.isclose(fit.x.sum(), 1.) or fit.x.min() < -1e-10:
        raise ValueError(fit.message)
    return fit.x


def margin(relative_losses, index):
    return np.delete(relative_losses, index, axis=1).min(axis=1)


def archive(root, site, receiving):
    folder = root / ("held" if receiving else "development")
    source = folder / f"{site}_inputs.npz"
    roster = pd.read_csv(folder / f"{site}_roster.csv.gz")
    with np.load(source) as z:
        names = z["features"].tolist()
        ids = z["ids"]
        context = z["training_ids"][historical_context(z["training_ids"])]
        np.testing.assert_equal(ids, roster.center.to_numpy())
        bank = {name: z["q"][:, names.index(name)] for name in (
            "nci", "minimum", "product", "additive", "a", "b", "pair_growth",
            "physical", "unweighted", "activity_growth")}
        bank["pair_shift"] = bank["nci"] + z["q"][:, names.index("pair_offset")]
    classic = {p.stem[3:]: np.load(p) for p in sorted((folder/"classical").glob(site+"_*.npy"))}
    if len(classic) != 40:
        raise ValueError(f"{site} has {len(classic)} classical models, expected 40")
    bank.update(classic)
    for head in HEADS:
        with np.load(folder/"neural"/f"{site}_{head}.npz") as z:
            np.testing.assert_equal(ids, z["ids"])
            if z["predictions"].shape != (5,len(ids)):
                raise ValueError("Incomplete neural panel")
            bank["neural_"+head] = z["predictions"].astype(float).mean(0)

    if receiving:
        for engine in ("tabdpt","tabicl","kumo"):
            for label in ("direct","physical","nci"):
                with np.load(folder/"public"/f"{site}_{engine}_{label}.npz") as z:
                    np.testing.assert_equal(ids,z["ids"])
                    np.testing.assert_equal(context,z["training"])
                    if z["source"] != hashlib.sha256(source.read_bytes()).hexdigest():
                        raise ValueError("The pretrained model inputs changed")
                    for key, col in zip(z["names"], z["values"].T, strict=True):
                        bank[f"{engine}_{label}_{key}"] = col
        for label in ("direct","physical","nci"):
            medians = [bank[f"{e}_{label}_median"] for e in ("tabicl","tabdpt","kumo")]
            bank[f"public_{label}_median"] = np.median(medians, axis=0)

    for name, members in [("uniform", LEARNERS+NEURAL), ("mean_neural",NEURAL),
                          ("mean_boosting",LEARNERS), ("mean_nci",[f+"_nci" for f in BOOSTERS])]:
        bank[name] = np.mean([bank[k] for k in members], axis=0)
    if any(v.shape != (len(roster),) or not np.isfinite(v).all() for v in bank.values()):
        raise ValueError("Nonfinite or missing forecasts")
    return bank, roster


def fit_and_freeze(root):
    development = []
    for site in SITES:
        bank, rows = archive(root,site,False)
        truth = np.load(root/"development"/f"{site}_truth.npy")
        development.append((bank,truth,rows.pair.to_numpy()))
    fits = {}
    for key, group in [(NOMINEE, LEARNERS+NEURAL), ("stack_no_boosters",NEURAL),
                       ("stack_no_neural",LEARNERS),
                       ("stack_no_adaptive", LEARNERS+NEURAL[1:])]:
        weights = stack_weights(development, group)
        fits[key] = dict(zip(group, weights))

    def apply(bank):
        for key, mix in fits.items():
            bank[key] = sum(bank[name]*weight for name, weight in mix.items())

    report = {"weights":fits, "development":{}, "held":{}}
    for site, (old, truth, pair) in zip(SITES, development):
        apply(old)
        report["development"][site] = dict(observations=len(pair), pairs=len(set(pair)),
            mae={k: float(np.average(abs(v-truth), weights=pair_weights(pair))) for k,v in old.items()})
        bank, roster = archive(root,site,True)
        apply(bank)
        target = root/"held"/f"{site}_issued.npz"
        with target.open("xb") as stream:
            np.savez_compressed(stream, ids=roster.center.to_numpy(), names=list(bank),
                                values=np.column_stack(list(bank.values())))
        report["held"][site] = dict(rows=len(roster), methods=len(bank),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    with (root/"nomination.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    return report


def assignment_control(rows, observed, predicted):
    """Measure exact expected error under random reassignment of forecasts within pair."""
    pooled = rows[["line", "pair"]].assign(observed=observed, predicted=predicted)
    pooled = pooled.groupby(["pair", "line"], as_index=False).median()
    pooled = pooled[pooled.groupby("pair").line.transform("size") >= 2].reset_index(drop=True)
    expected = np.empty(len(pooled))
    for _, group in pooled.groupby("pair", sort=False):
        loss = np.abs(group.observed.to_numpy()[:, None] - group.predicted.to_numpy())
        expected[group.index] = loss.mean(axis=1)
    original = abs(pooled.observed.to_numpy()-pooled.predicted.to_numpy())
    pairs = pooled.pair.to_numpy()
    weights = pair_weights(pairs)
    gain = (expected-original).astype(np.float32)
    sampled = draw_scores(gain[:,None], pairs, [pooled.line.to_numpy()], 32768)
    return dict(pairs=pooled.pair.nunique(), cells_and_pairs=len(pooled), lines=pooled.line.nunique(),
                correct=np.average(original, weights=weights),
                random_expected_error=np.average(expected, weights=weights),
                gain=np.average(gain,weights=weights), interval=np.quantile(sampled,[.025,.975]).tolist())


def omissions(errors, pairs, grouping, index):
    """Recompute pair means and the best rival after omitting each cluster in turn."""
    differences = []
    for label in np.unique(grouping):
        keep = grouping != label
        mean = np.average(errors[keep], weights=pair_weights(pairs[keep]), axis=0)
        differences.append(float(np.delete(mean,index).min()-mean[index]))
    return dict(count=len(differences),minimum=min(differences),maximum=max(differences),
                positive=int(np.sum(np.array(differences)>0)))


def score(folder, site):
    with np.load(folder/f"{site}_issued.npz") as packet:
        values = packet["values"]
        names = packet["names"].tolist()
        roster = pd.read_csv(folder/f"{site}_roster.csv.gz")
        np.testing.assert_equal(roster.center.to_numpy(), packet["ids"])
        with np.load(folder/f"{site}_outcomes.npz") as late:
            np.testing.assert_equal(late["ids"], packet["ids"])
            observed = late["values"]
    valid = np.isfinite(observed)
    rows = roster.loc[valid]
    pairs = rows.pair.to_numpy()
    errors = abs(values[valid]-observed[valid,None])
    weights = pair_weights(pairs)
    mae = np.average(errors, weights=weights, axis=0)
    i = names.index(NOMINEE)
    best = min((j for j in range(len(names)) if j != i), key=lambda j:mae[j])
    output = dict(issued=len(valid), measured=len(rows), lines=rows.line.nunique(),
                  experiments=rows.experiment.nunique(), dates=rows.date.nunique(),
                  plates=len(rows[["experiment","plate"]].drop_duplicates()), pairs=rows.pair.nunique(),
                  nominee=NOMINEE, mae=mae[i], rank=int((mae<mae[i]-1e-10).sum()+1),
                  competitor=names[best], best_mae=mae[best], gain=mae[best]-mae[i],
                  relative_gain=1-mae[i]/mae[best], method_count=len(names))
    equivalents = [name for j,name in enumerate(names) if j!=i and np.allclose(values[:,j],values[:,i],atol=1e-9,rtol=0.)]
    output["equivalent"] = equivalents
    output["cell_assignment"] = assignment_control(rows, observed[valid], values[valid, i])
    output["omissions"] = {key:omissions(errors,pairs,rows[key].to_numpy(),i)
                            for key in ("line", "date", "pair", "experiment")}
    for grouping,axis in [("date",rows.date),("experiment",rows.experiment)]:
        sampled = draw_scores(errors.astype(np.float32), pairs, [rows.line.to_numpy(),axis.to_numpy()],32768)
        deltas = sampled - sampled[:,i,None]
        gains = margin(deltas, i)
        relative = 1 - sampled[:,i]/np.delete(sampled,i,axis=1).min(1)
        output[grouping] = dict(draws=len(gains), interval=np.quantile(gains,[.025,.975]).tolist(),
            simultaneous95=np.quantile(gains,[.025/8,1-.025/8]).tolist(),
            relative_interval=np.quantile(relative,[.025,.975]).tolist(),
            fraction_exceeding={str(mark):float(np.mean(relative>mark)) for mark in (0.,.02,.05)})
        if grouping == "date":
            bounds = mae-mae[i]-norm.isf(.05/(200*201))*deltas.std(0,ddof=1,dtype=float)
            output["conservative_normal_lower"] = np.delete(bounds,i).min()
            output["empirical_sequence_lower"] = np.quantile(gains, .05/(200*201))
            output["allocated_probability"] = .05/(200*201)
            output["effective_tail_draws"] = len(gains)*.05/(200*201)
            output["scores"] = {name:dict(mae=mae[j], gain=mae[j]-mae[i],
                interval=np.quantile(deltas[:,j],[.025,.975]).tolist()) for j,name in enumerate(names)}
    short = [name for name in names if name.startswith(("tabdpt_","kumo_","tabicl_","public_","context_"))]
    strongest = min(short,key=lambda name:output["scores"][name]["mae"])
    output["best_small_context"] = strongest
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("step", choices=["freeze","score"])
    args = cli.parse_args()
    if args.step == "freeze":
        nomination = fit_and_freeze(args.folder)
        print(nomination["held"])
    else:
        results = {site:score(args.folder/"held",site) for site in SITES}
        (args.folder/"scores.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
        print({site:(s["mae"],s["best_mae"],s["date"]) for site,s in results.items()})
