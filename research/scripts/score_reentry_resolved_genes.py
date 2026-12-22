"""Check predictive coverage of rescued historical RNA labels on known receiving studies."""
import argparse
from pathlib import Path

import numpy as np

from phase_clock_transfer import write_json
from reentry_expression import FAN_HOURS, GRID, digest, interpolate, methods, read_json, synthesis
from reentry_wi38 import HOURS, read_counts
from score_reentry_expression import observed, summarize


def score(raw, donor, identities):
    weights, roster = read_json(donor), read_json(identities)
    if digest(donor) != roster["donor_sha256"] or digest(raw/"hgnc.tsv") != roster["hgnc_sha256"]:
        raise ValueError("Identity map does not match donor or annotation")
    replaced = {symbol: old for symbol, old in roster["canonical_to_source"].items() if symbol != old}
    pos = {label: j for j, label in enumerate(weights["genes"])}
    result = {}
    donors = {}
    receiving = read_counts(raw, ("Q", "3hR", "6hR"))
    external = {g: np.array([receiving[s][g].mean() for s in ("3hR", "6hR")]) for g in receiving["Q"]}
    for study in ("Chang", "Waters", "Sun"):
        if study == "Sun":
            times, measured = HOURS, external
        else:
            times, measured = observed(raw, study, 24., set(replaced))
            donors[study] = (times, measured)
        genes = sorted(g for g in replaced if g in measured and np.isfinite(measured[g]).all())
        if not genes:
            result[study] = {"n": 0}
            continue
        truth = np.stack([measured[g] for g in genes])
        prediction = methods(weights, [pos[replaced[g]] for g in genes])
        scored = {k: interpolate(GRID, prediction[k], times[times>0]) for k in ("constant", "donor", "half_donor", "entry", "half_entry")}
        result[study] = summarize(scored, truth[:, times>0], genes, {"rescued": set(genes)}, times[times>0])["rescued"]
    # On genes with all three donors apply the same fixed serum weights used
    # by the independently scored early forecast. No Sun measurements enter fitting.
    shared = sorted(g for g in replaced if g in external and all(g in series and np.isfinite(series[g]).all()
                    for _, series in donors.values()))
    if shared:
        pars = weights["fits"]["entry"]
        basis, initial = np.array(pars["basis"]), np.array(pars["initial"])
        donor_values = {s: (t, np.stack([m[g] for g in shared])) for s, (t, m) in donors.items()}
        donor_values["Fan"] = (np.array(FAN_HOURS), np.array(weights["donor_log2"])[[pos[replaced[g]] for g in shared]])
        empirical = np.zeros((len(shared), len(HOURS)))
        kinetics = np.zeros_like(empirical)
        for label, (t, profile) in donor_values.items():
            ix = (t*4).astype(int)
            coef = synthesis(basis[ix], 2.**profile.T - initial[ix, None], .1)
            response = np.log2(np.maximum(1.e-10, coef.T@basis.T+initial))
            fraction = .5 if label == "Chang" else .25
            kinetics += fraction*interpolate(GRID, response, HOURS)
            empirical += fraction*np.stack([np.interp(HOURS, t, v) for v in profile])
        preds = {"constant": 0.*empirical, "empirical": empirical, "kinetic": kinetics,
                 "half_empirical": .5*empirical, "half_kinetic": .5*kinetics}
        result["Sun_three_donors"] = summarize(preds, np.stack([external[g] for g in shared]), shared,
                                                {"rescued": set(shared)}, HOURS)["rescued"]
    return {"prior_studies_reanalyzed": True, "rescued_features": len(replaced), "identity_sha256": digest(identities),
            "scores": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "donor", "identities", "output"):
        parser.add_argument(field, type=Path)
    params = parser.parse_args()
    write_json(params.output, score(params.raw, params.donor, params.identities))
    print(digest(params.output))
