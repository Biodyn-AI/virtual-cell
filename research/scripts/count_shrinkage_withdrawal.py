"""Shrink a measured RNA response by its sampling precision, then forecast its recovery.

Use full-library counts on matching gene axes; both input libraries must have positive totals.
The posterior weights represent counting precision conditional on the cells sampled.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from cross_line_withdrawal import GRID, LINES, LIGANDS, OFF, counts, hash_file, read, save

RULES = tuple(f"fraction_{a:g}" for a in np.arange(9)/8) + tuple(f"days_{half:g}" for half in GRID)


def reliability(raw, variance, eligible):
    if not np.any(eligible):
        raise ValueError("No sufficiently measured genes for the prior")
    prior = max(0., float(np.mean(raw[eligible]**2 - variance[eligible])))
    positive = (prior + variance) > 0
    return prior, np.divide(prior, prior+variance, out=np.zeros_like(raw), where=positive)


def count_anchors(control, exposed):
    """Estimate posterior log fold changes without any washout samples or unreserved controls."""
    control, exposed = np.asarray(control), np.asarray(exposed)
    if control.ndim != 1 or control.shape != exposed.shape or control.size == 0:
        raise ValueError("Expected two full libraries on the same gene axis")
    if any(not np.isfinite(v).all() or (v < 0).any() or not np.equal(v, np.floor(v)).all()
           or v.sum() <= 0 for v in (control,exposed)):
        raise ValueError("Library counts must be finite nonnegative integers")
    usable = (control>0) & (exposed>0)
    raw = np.zeros(len(control),float)
    variance = np.full(len(control), np.inf)
    raw[usable] = np.log2(exposed[usable]/exposed.sum()) - np.log2(control[usable]/control.sum())
    variance[usable] = ((1/exposed[usable] - 1/exposed.sum()) + (1/control[usable] - 1/control.sum())) / np.log(2)**2
    prior, weight = reliability(raw, variance, (control>=10) & (exposed>=10))
    return {"raw": raw, "shrunk": raw*weight, "weight": weight, "usable": usable, "prior_variance": prior}


def predict(anchor, days_off, rule):
    """Return time-by-gene log₂ forecasts using a retention fraction or an exponential half-life."""
    anchor, days = np.asarray(anchor,dtype=float), np.asarray(days_off,dtype=float)
    if days.ndim != 1 or anchor.ndim != 1 or not np.isfinite(days).all() or not np.isfinite(anchor).all() or (days<0).any():
        raise ValueError("Nonnegative durations and a finite vector of starting log folds are required")
    kind, parameter = rule.split("_")
    parameter = float(parameter)
    if kind == "fraction" and 0 <= parameter <= 1:
        retained = np.full(len(days), parameter)
    elif kind == "days" and np.isfinite(parameter) and parameter > 0:
        retained = 2**(-days/parameter)
    else:
        raise ValueError("Invalid retention rule")
    # Weighted log-sum-exp avoids cancellation for deeply repressed genes.
    with np.errstate(divide="ignore"):
        original = np.log(retained)[:,None]+np.log(2)*anchor
        return np.logaddexp(original, np.log1p(-retained)[:,None])/np.log(2)


def select_rule(by_line, omitted=None):
    donors = [scores for line,scores in by_line.items() if line != omitted]
    if not donors:
        raise ValueError("A cell line cannot select parameters on its own outcomes")
    return min(donors[0], key=lambda rule: np.mean([scores[rule] for scores in donors]))


def benchmark(source, results):
    frozen_path = results/"cross_line_withdrawal_frozen.json.gz"
    old_path = results/"cross_line_withdrawal_scores.json.gz"
    frozen, old = read(frozen_path), read(old_path)
    if old["registration_sha256"] != hash_file(frozen_path):
        raise ValueError("Prior scores did not use these anchors")
    for filename, expected in frozen["sha256"].items():
        if hash_file(source/filename) != expected:
            raise ValueError("Changed public input "+filename)
    panel = read(results/"tgfb_lab_consensus_fit.json.gz")["gains"]
    errors, precision = {}, {}
    for line in LINES:
        precision[line] = {}
        for ligand in LIGANDS:
            held = counts(source,line,ligand,False)
            seed = frozen["seeds"][line][ligand]
            if seed["genes"] != held["genes"]:
                raise ValueError("Gene axis changed")
            start, later = np.array(seed["counts"]), np.array(held["counts"])
            is_panel = np.array([g in panel for g in seed["genes"]])
            precision[line][ligand] = {}
            for control in (0,1):
                anchors = count_anchors(start[:,control], start[:,2])
                precision[line][ligand]["AB"[control]] = anchors["prior_variance"]
                for floor in (10,30):
                    enough = (start.min(axis=1)>=floor) & (later.min(axis=1)>=floor)
                    for name, mask in (("transcriptome",enough), ("MCF10A_panel",enough & is_panel)):
                        section = f"{name}_floor{floor}_seed{'AB'[control]}"
                        n = int(mask.sum())
                        previous = old["sections"][section][line][ligand]
                        if n != previous["genes"] or not n:
                            raise ValueError("Changed common support or empty roster")
                        observed = np.log2(later[mask]/later.sum(axis=0)).T - np.log2(start[mask,1-control]/start[:,1-control].sum())
                        methods = {}
                        for mode in ("raw","shrunk"):
                            methods[mode] = {rule: np.abs(observed-predict(anchors[mode][mask], OFF, rule)).mean(axis=1).tolist()
                                             for rule in RULES}
                        for rule, reference in (("fraction_0","untreated"),("fraction_0.5","half_amplitude"),("fraction_1","persistence")):
                            if not np.allclose(methods["raw"][rule],previous["clock_mae"][reference],rtol=1e-12,atol=1e-12):
                                raise ValueError("Anchor or scoring changed relative to published baseline")
                        errors.setdefault(section,{}).setdefault(line,{})[ligand] = {
                            "genes":n, "median_reliability":float(np.median(anchors["weight"][mask])), "methods": methods}
    cells, summary = {}, {}
    cook_rules = {}
    for section, lines in errors.items():
        cells[section], summary[section] = {}, {}
        broad = errors[section.replace("MCF10A_panel","transcriptome")]
        for ligand in LIGANDS:
            by_mode = {mode: {line: broad[line][ligand]["methods"][mode] for line in LINES} for mode in ("raw","shrunk")}
            if section == "transcriptome_floor10_seedA":
                cook_rules[ligand] = {mode: select_rule(donors) for mode,donors in by_mode.items()}
            outcomes = {}
            for line in LINES:
                selected = {mode: select_rule(donors,line) for mode,donors in by_mode.items()}
                row = lines[line][ligand]
                raw, shrunk = row["methods"]["raw"], row["methods"]["shrunk"]
                outcomes[line] = {"genes":row["genes"], "median_reliability":row["median_reliability"],
                                  "rules_from_other_lines":selected, "clock_mae":{
                                      "untreated": raw["fraction_0"], "half_amplitude": raw["fraction_0.5"],
                                      "count_aware_half": shrunk["fraction_0.5"], "other_lines_raw": raw[selected["raw"]],
                                      "other_lines_count_aware": shrunk[selected["shrunk"]],
                                      "raw_at_count_aware_rule": raw[selected["shrunk"]],
                                      "count_aware_at_raw_rule": shrunk[selected["raw"]]}}
            cells[section][ligand] = outcomes
            summary[section][ligand] = {method: float(np.mean([o["clock_mae"][method] for o in outcomes.values()]))
                                        for method in outcomes[LINES[0]]["clock_mae"]}
    return {"cells":cells,"equal_line_clock_mae":summary,"prior_variance":precision,
            "all_Cook_rules_for_external_use":cook_rules,"original_registration":hash_file(frozen_path),
            "original_scores":hash_file(old_path),"script_sha256":hash_file(Path(__file__))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True,dest="operation")
    run = modes.add_parser("benchmark")
    run.add_argument("source",type=Path)
    run.add_argument("results",type=Path)
    run.add_argument("output",type=Path)
    forecast = modes.add_parser("predict",help="JSON with genes, control counts and exposed counts, on the complete library gene axis")
    forecast.add_argument("libraries",type=Path)
    forecast.add_argument("--days-off",type=float,nargs="+",required=True)
    forecast.add_argument("--rule",required=True,help="For example fraction_0.5 or days_2")
    args = parser.parse_args()
    if args.operation=="benchmark":
        save(args.output,benchmark(args.source,args.results))
    else:
        libraries = json.loads(args.libraries.read_text())
        seed = count_anchors(libraries["control"],libraries["exposed"])
        if len(set(libraries["genes"])) != len(libraries["genes"]) or len(libraries["genes"]) != len(seed["weight"]):
            raise ValueError("Gene identifiers must be unique and aligned to the input counts")
        print(json.dumps({"genes":libraries["genes"],"available":seed["usable"].tolist(),"weight":seed["weight"].tolist(),
                          "prior_variance":seed["prior_variance"],"days_off":args.days_off,
                          "predicted_log2":predict(seed["shrunk"],args.days_off,args.rule).tolist()},allow_nan=False))
