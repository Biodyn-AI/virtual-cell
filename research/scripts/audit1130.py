"""Post-score diagnostics, including a hindsight convex oracle. No new forecasts."""
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

from scripts import citrate1130_trial as glucose
from scripts import glutamine1130 as glutamine
from scripts.citrate1117 import native, sealed


def convex_loss(bank, truth, weights):
    """Minimum total variation achievable with a common convex combination of all controls."""
    controls = np.column_stack([pred.ravel() for k, pred in bank.items() if k != "new"])
    rows, cols = controls.shape
    cost = np.r_[np.zeros(cols), np.repeat(weights, truth.shape[1]) / 2]
    identity = sparse.eye(rows)
    lhs = sparse.vstack([sparse.hstack([sign*controls, -identity]) for sign in (-1, 1)])
    total = np.r_[np.ones(cols), np.zeros(rows)]
    with warnings.catch_warnings():
        # SciPy passes the thread limit directly to HiGHS.
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        fit = linprog(cost, lhs, np.r_[-truth.ravel(), truth.ravel()],
                      total[None, :], [1.], options={"threads": 1})
    if not fit.success:
        raise ValueError(fit.message)
    applied = (controls @ fit.x[:cols]).reshape(truth.shape)
    loss = weights @ abs(truth-applied).sum(1)/2
    np.testing.assert_allclose(fit.fun, loss, atol=1e-7)
    return float(loss)


def duplicate_count(query, source):
    seen = {tuple(row) for row in source}
    return sum(tuple(row) in seen for row in query)


def verify(bank, truth, w, report):
    # Recompute the winning pair at every absolute-error breakpoint, without the median solver.
    a, b, _ = report["pair"]
    delta = bank[a] - bank[b]
    keep = delta != 0
    coeff = (truth - bank[b])[keep] / delta[keep]
    points = np.unique(np.clip(np.r_[0., 1., coeff], 0., 1.))
    pair_loss = min(w @ abs(truth-bank[b]-p*delta).sum(1)/2 for p in points)
    np.testing.assert_allclose(pair_loss, report["pair_loss"], atol=1e-12)
    loss = np.sum([weight * sum(abs(pred-target))/2 for weight, pred, target in zip(w, bank["new"], truth)])
    np.testing.assert_allclose(loss, report["loss"]["new"], atol=1e-12)
    lower = convex_loss(bank, truth, w)
    if lower > pair_loss + 1e-7:
        raise ValueError("Convex oracle cannot be worse than the pair")
    summary = dict(nominee=loss, pair=pair_loss, all_controls=lower, controls=len(bank)-1,
                   mass_mae=float(w @ abs(bank["new"][:, 0] - truth[:, 0])))
    if truth.shape[1] == 7 and "mass_mae" in report:
        np.testing.assert_allclose(summary["mass_mae"], report["mass_mae"]["new"], atol=1e-12)
    return summary


def audit_glucose(folder):
    base = folder.parents[1]
    packet = json.loads((folder / "freeze.json").read_text())
    sealed(folder, "freeze", glucose.run(folder, "freeze"), False)
    blocks = list(glucose.development(base, packet["pins"]))
    fits = {lab: glucose.model.fit(blocks, lab) for lab in packet["fits"]}
    tissue = native.frozen_fit(base / "2026-12-22-precision-1094",
                               json.loads(Path("results/transfer1084_freeze.json").read_text()))
    a, b, bundles = glucose.predictions(blocks, fits, tissue, base, packet["pins"], True)
    frozen = glucose.previous.digest(folder / "freeze.json")
    first = sealed(folder, "precursors", dict(freeze=frozen, entries=a), False)
    issued = sealed(folder, "issued", dict(precursors=first, entries=b), False)
    scores = dict(issued=issued, **glucose.score(bundles))
    sealed(folder, "scores", scores, False)
    audit = {"duplicates": {}}
    for lab in glucose.FRESH:
        _, panel = glucose.read(lab, base / glucose.CITRATE, packet["pins"], False)
        x = panel["lactate"][1]
        source = glucose.model.training(blocks, lab)[0][:, :9]
        audit["duplicates"][lab] = duplicate_count(x, source)
    for task, col in (("conditional", 1), ("precursors", 0)):
        records = scores[task]["comparisons"]
        by_kind = {"development": [], "primary": []}
        checks = {}
        for name, rows in bundles.items():
            kind, lab = name.split("/")
            if kind not in by_kind:
                continue
            bank, truth, w, g = glucose.assemble([(p[col], t[:, col:], w, g) for p, t, w, g in rows])
            by_kind[kind].append((bank, truth, w, g))
            checks[name] = verify(bank, truth, w, records[name])
            if col:
                checks[name].pop("mass_mae")
        for kind, entries in by_kind.items():
            bank, truth, w, _ = glucose.assemble(entries)
            name = kind + "/shared"
            checks[name] = verify(bank, truth, w, records[name])
            if col:
                checks[name].pop("mass_mae")
        audit[task] = checks
    return audit


def audit_glutamine(folder):
    packet = glutamine.run(folder, "freeze")
    raw = {s: glutamine.read(s, folder.parents[1] / glucose.CITRATE, pin) for s, pin in packet["pins"].items()}
    issued = dict(freeze=glucose.previous.digest(folder / "glutamine_freeze.json"))
    scores, audit = {}, {}
    for task in ("malate", "citrate"):
        issued[task], held = glutamine.issue(raw, task)
        scores[task] = glutamine.score(issued[task], held, task)
        checks, aggregate = {}, []
        blocks = {sid: glutamine.profiles(*v, task)[0] for sid, v in raw.items()}
        for lab, rows in held.items():
            if not rows:
                continue
            bank, truth, w, g = glucose.assemble(rows)
            check = verify(bank, truth, w, scores[task]["entries"][lab])
            source = glutamine.sources(blocks, lab, task)
            query = np.concatenate([v[0] for sid, v in blocks.items() if glutamine.STUDIES[sid][0] == lab])
            check["duplicates"] = duplicate_count(query, np.concatenate([v[0] for v in source.values()]))
            checks[lab] = check
            if task == "malate" or lab != "Michigan":
                aggregate.append((bank, truth, w, g))
        bank, truth, w, _ = glucose.assemble(aggregate)
        checks["pooled"] = verify(bank, truth, w, scores[task]["pooled"])
        audit[task] = checks
    locked = sealed(folder, "glutamine_issued", issued, False)
    sealed(folder, "glutamine_scores", dict(issued=locked, **scores), False)
    audit["missing_by_family"] = {
        sid: {k: int((~np.isfinite(x)).any(1).sum()) for k, x in families.items()}
        for sid, (_, families) in raw.items()}
    return audit


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    diagnostics = dict(glucose=audit_glucose(folder), glutamine=audit_glutamine(folder))
    sealed(folder, "audit", diagnostics, True)
    print(json.dumps(diagnostics, indent=2, allow_nan=False))
