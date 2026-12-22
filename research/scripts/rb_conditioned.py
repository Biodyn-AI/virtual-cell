"""Transfer a one-way CDK2-conditioned native RB observer between MCF10A laboratories."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit

from lineage_clock import load, save
from rb_independent_division import ARMS, CLOCKS, digest
from rb_inheritance_transfer import equal_weights, metrics
from rb_lineage_division import AGES, coefficients

PARENT = "84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216"
METHODS = (
    "direct",
    "log_reporter",
    "mass_action",
    "native_rel",
    "native_abs",
    "native_half",
    "direct_plus_native_rel",
    "direct_plus_native_abs",
)


def rates(xml_file):
    import libsbml

    xml = gzip.decompress(xml_file.read_bytes())
    if hashlib.sha256(xml).hexdigest() != PARENT:
        raise ValueError("Wrong native profile")
    document = libsbml.readSBMLFromString(xml.decode())
    model = document.getModel()
    laws = {
        "vC7": "k323_1 * (pRBp / (k323_2 + pRBp)) * Me * Nucleus",
        "vC8": "k324_1 * (pRBpp / (k324_2 + pRBpp)) * Nucleus",
        "vC12": "k328 * pRBpp * Nucleus",
    }
    contains_hyper = {
        r.getId()
        for r in model.getListOfReactions()
        if any(
            a.getSpecies() == "pRBpp"
            for a in [*r.getListOfReactants(), *r.getListOfProducts()]
        )
    }
    if contains_hyper != set(laws):
        raise ValueError("Hyper-RB reactions have changed")
    for name, law in laws.items():
        actual = libsbml.formulaToL3String(
            model.getReaction(name).getKineticLaw().getMath()
        )
        if actual != law:
            raise ValueError(actual)
    return [
        model.getParameter(n).getValue() for n in ("k323_2", "k324_1", "k324_2", "k328")
    ]


def equilibrium(hyper, mono, ratio, kinetics):
    """Solve the relative flux balance on the finite mono-plus-hyper pool."""
    km_in, v_out, km_out, decay = kinetics
    ratio, hyper, mono = np.broadcast_arrays(
        np.asarray(ratio, dtype=float), hyper, mono
    )
    if (ratio < 0).any() or (hyper <= 0).any() or (mono <= 0).any():
        raise ValueError("Invalid native state or activity")
    total = hyper + mono
    lo = np.zeros_like(total)
    hi = total.copy()
    scale = (v_out * hyper / (km_out + hyper) + decay * hyper) / (mono / (km_in + mono))
    # Forward flux decreases with hyperphosphorylated RB, and loss increases.
    for _ in range(46):
        mid = (lo + hi) / 2
        substrate = total - mid
        forward = ratio * scale * substrate / (km_in + substrate)
        lower = forward > v_out * mid / (km_out + mid) + decay * mid
        lo = np.where(lower, mid, lo)
        hi = np.where(lower, hi, mid)
    return (lo + hi) / 2


def reading(method, signal, hyper, mono, setup):
    r = np.clip(np.asarray(signal, dtype=float), 0.0001, 2.5)
    ref = setup["reference"]
    donor_h = setup["donor_state"][0]
    if method == "direct":
        return r
    if method == "log_reporter":
        return np.log2(r / ref)
    assign = 0.5 if method == "native_half" else 1.0
    ratio = 1.0 + assign * (r / ref - 1.0)
    if method == "mass_action":
        # First-order phosphorylation and loss with the same amount of RB in play.
        observed = (hyper + mono) * ratio * hyper / (mono + ratio * hyper)
    else:
        observed = equilibrium(hyper, mono, ratio, setup["kinetics"])
    baseline = donor_h if method == "native_abs" else hyper
    return np.log2(observed / baseline)


def observer_basis(method, r, hyper, mono, setup):
    key = method.removeprefix("direct_plus_")
    if key == "fixed_state":
        key = "native_rel"
        hyper, mono = setup["donor_state"]
    center, slope, k1, k2 = setup["scales"][key]
    level = setup["reference"] + (reading(key, r, hyper, mono, setup) - center) / slope
    return np.column_stack(
        [level, np.maximum(0, level - k1), np.maximum(0, level - k2)]
    )


def matrix(age, known, direct, state=None):
    flags = np.column_stack([age == a for a in AGES[1:]])
    baseline = np.column_stack([np.ones(len(age)), flags, known])
    if direct is None:
        return baseline
    feat = np.column_stack([direct, *[direct * f[:, None] for f in flags.T]])
    if state is None:
        return np.column_stack([baseline, feat])
    diff = state - direct
    return np.column_stack(
        [baseline, feat, diff, *[diff * f[:, None] for f in flags.T]]
    )


def fit(source, native, sbml, controls=False):
    paths = sorted(source.glob("cellinfo_*.json.gz"))
    if len(paths) != 8:
        raise ValueError("Expected Min donor sites")
    rows = [r for p in paths for r in load(p)["rows"] if r["cdk2"] is not None]
    x = np.array([r["cdk2"] for r in rows])
    age = np.array([r["age"] for r in rows])
    w = equal_weights(rows)
    ordered = np.argsort(x)
    ref = float(x[ordered][np.searchsorted(np.cumsum(w[ordered]), w.sum() / 2)])
    curves = load(native)
    if curves["parent_model_sha256"] != PARENT or curves["p21_knockout"]:
        raise ValueError("Expected wild-type Min reference state")
    h, m = (curves["arms"]["DMSO"][n][0] for n in ("pRBpp", "pRBp"))
    setup = {
        "reference": ref,
        "donor_state": [h, m],
        "kinetics": rates(sbml),
        "scales": {},
    }
    for method in METHODS:
        if method.startswith("direct_plus"):
            continue
        vals = reading(
            method, np.array([ref, ref - 0.0001, ref + 0.0001, 0.5, 1.2]), h, m, setup
        )
        center = float(vals[0])
        slope = float((vals[2] - vals[1]) / 0.0002)
        setup["scales"][method] = [
            center,
            slope,
            *list(ref + (vals[3:] - center) / slope),
        ]
    y = np.array([r["split"] for r in rows], float)
    known = np.array([r["mother_hours"] is not None for r in rows])
    direct = observer_basis("direct", x, h, m, setup)
    coef = {"age": coefficients(matrix(age, known, None), y, w, False)}
    selected = (
        (
            "direct",
            "direct_plus_log_reporter",
            "direct_plus_mass_action",
            "direct_plus_fixed_state",
        )
        if controls
        else METHODS
    )
    for name in selected:
        state = observer_basis(name, x, h, m, setup)
        predictors = (
            matrix(age, known, direct, state)
            if name.startswith("direct_plus")
            else matrix(age, known, state)
        )
        coef[name] = coefficients(predictors, y, w, False)
    return {
        "setup": setup,
        "coefficients": coef,
        "sites": {p.name: digest(p) for p in paths},
        "native_sha256": digest(native),
        "sbml_sha256": digest(sbml),
        "donor_decisions": len(rows),
    }


def predict(rows, arm, curves, fit):
    hour = np.array([r["hour"] for r in rows])
    age = np.array([r["age"] for r in rows])
    s = np.array([r["cdk2"] for r in rows])
    known = np.zeros(len(rows))
    grid = np.array(AGES)
    if np.any((age < min(grid)) | (age > max(grid))) or not np.isin(hour, CLOCKS).all():
        raise ValueError("Out-of-support receiving observation")
    hi = np.clip(np.searchsorted(grid, age), 1, len(grid) - 1)
    lo = hi - 1
    fraction = (age - grid[lo]) / (grid[hi] - grid[lo])
    hyper, mono = (
        np.interp(hour, curves["hours"], curves["arms"][arm][key])
        for key in ("pRBpp", "pRBp")
    )
    setup = fit["setup"]
    direct = observer_basis("direct", s, hyper, mono, setup)
    pred = {}
    for name, co in fit["coefficients"].items():

        def at(ages):
            if name == "age":
                return expit(matrix(ages, known, None) @ co)
            state = observer_basis(name, s, hyper, mono, setup)
            design = (
                matrix(ages, known, direct, state)
                if name.startswith("direct_plus")
                else matrix(ages, known, state)
            )
            return expit(design @ co)

        pred[name] = (1 - fraction) * at(grid[lo]) + fraction * at(grid[hi])
    pred["zero_assignment"] = pred["age"]
    pred["direct_plus_zero_assignment"] = pred["direct"]
    return pred


def score(prepared, receiver, trained):
    if receiver["parent_model_sha256"] != PARENT or not receiver["p21_knockout"]:
        raise ValueError("Expected p21-null receiving state")
    src = prepared["source_sha256"]
    if not all(src.get(k) == v for k, v in trained["sites"].items()):
        raise ValueError("Min site source identity changed")
    summary = {}
    bounds = {}
    for arm in ARMS:
        rows = prepared["groups"][arm]
        y = np.asarray([r["y"] for r in rows], bool)
        h = np.array([r["hour"] for r in rows])
        pred = predict(rows, arm, receiver, trained)
        limits = {}
        for clock in CLOCKS:
            v = receiver["arms"][arm]
            j = receiver["hours"].index(clock)
            base = v["pRBpp"][j]
            cap = base + v["pRBp"][j]
            limits[clock] = {
                "mono_plus_hyper_nM": cap,
                "unconditioned_hyper_nM": base,
                "unidentified_hyper_nM": [0, cap],
            }
        bounds[arm] = limits
        out = {}
        for k, mask in (
            ("all", np.full(len(y), True)),
            ("resolved", np.array([r["resolved"] for r in rows])),
        ):
            by_hour = {
                clock: {
                    key: metrics(y[mask & (h == clock)], p[mask & (h == clock)])
                    for key, p in pred.items()
                }
                for clock in CLOCKS
            }
            means = {
                key: {
                    kind: float(
                        np.mean(
                            [
                                q[key][kind]
                                for q in by_hour.values()
                                if q[key][kind] is not None
                            ]
                        )
                    )
                    for kind in ("brier", "auc")
                }
                for key in pred
            }
            out[k] = {"mean": means, "by_hour": by_hour, "visits": int(mask.sum())}
        summary[arm] = out
    return {
        "arms": summary,
        "kinetic_bounds": bounds,
        "three_perturbation": {
            g: {
                k: {
                    m: float(np.mean([summary[a][g]["mean"][k][m] for a in ARMS[1:]]))
                    for m in ("brier", "auc")
                }
                for k in summary["MEKi"][g]["mean"]
            }
            for g in ("all", "resolved")
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    for name, inputs in (
        ("freeze", ("min", "native", "sbml")),
        ("score", ("prepared", "native", "trained")),
    ):
        sub = stages.add_parser(name)
        for feature in (*inputs, "output"):
            sub.add_argument(feature, type=Path)
        if name == "freeze":
            sub.add_argument("--controls", action="store_true")
        if name == "score":
            sub.add_argument("--sha256", required=True)
    args = cli.parse_args()
    if args.stage == "freeze":
        res = fit(args.min, args.native, args.sbml, args.controls)
    else:
        if digest(args.trained) != args.sha256:
            raise ValueError("Frozen donor model changed")
        res = score(load(args.prepared), load(args.native), load(args.trained))
        res["source_sha256"] = {
            f.name: digest(f) for f in (args.trained, args.prepared, args.native)
        }
    save(args.output, res)
