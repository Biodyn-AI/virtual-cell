"""Paired uncertainty and sensitivity of the held-field division forecasts."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from lineage_clock import load, save


def compare(rows, baseline, candidate, bootstrap=False):
    """Positive differences favor the candidate. Give each field equal weight."""
    families = defaultdict(lambda: defaultdict(list))
    if len(rows) != len(baseline) or len(rows) != len(candidate):
        raise ValueError("Each scored landmark requires both predictions")
    for r, b, p in zip(rows, baseline, candidate):
        target = int(r["split"])
        families[r["field"]][r["id"].rsplit("/", 1)[0]].append((b-target)**2 - (p-target)**2)
    averages, draws = {}, []
    rng = np.random.default_rng(20261127)
    for field, lineages in sorted(families.items()):
        groups = list(lineages.values())
        totals = np.array([sum(g) for g in groups])
        sizes = np.array([len(g) for g in groups])
        averages[field] = float(totals.sum() / sizes.sum())
        if bootstrap:
            # Resample entire founding lineages inside each observed field,
            # preserving all daughters and repeated decisions belonging to each.
            index = rng.integers(0, len(groups), size=(5000, len(groups)))
            draws.append(totals[index].sum(axis=1) / sizes[index].sum(axis=1))
    out = {"gain":float(np.mean(list(averages.values()))), "gain_by_field":averages,
           "omit_one_field":{f:float(np.mean([a for k,a in averages.items() if k != f])) for f in averages if len(averages)>1}}
    if bootstrap:
        out["families_by_field"] = {f:len(g) for f,g in families.items()}
        out["within_field_family_bootstrap_95"] = np.quantile(np.mean(draws, axis=0), [.025,.975]).tolist()
    return out


def audit(folder):
    output = {}
    for task, filename, pairs in (
        ("OSM", "rb_sister_scores", (("age_time_ligand","family_RB"), ("matched_age_time","matched_family_RB"),
                                     ("matched_age_time","matched_age_time_sister"))),
        ("Clemson", "sister_clock_clemson",
         tuple((tier+"_"+age,tier+"_"+family) for tier in ("external","local")
               for age,family in (("age","age_family"),("empirical_age","empirical_family"),("constant","empirical_age"))))
    ):
        scored = load(folder/(filename+".json.gz"))
        rows, prob = scored["rows"], scored["predictions"]
        witnessed = [i for i,r in enumerate(rows) if r["sister_divided"]]
        output[task] = {
            "paired":{base+"_to_"+candidate:compare(rows,prob[base],prob[candidate],task=="OSM") for base,candidate in pairs},
            "sister_already_divided":{"visits":len(witnessed),"daughters":len({rows[i]["id"] for i in witnessed}),
                "subsequent_divisions":sum(rows[i]["split"] for i in witnessed),
                "mean_probabilities":{k:float(np.mean(np.array(v)[witnessed])) for k,v in prob.items()}}}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    save(args.output,audit(args.results))
