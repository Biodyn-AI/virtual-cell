"""Conservative adjudication and compact public point summaries for study 658."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from scripts.systems_renewal_score import LOCK, PLAN, ASSAYS, save, digest


TESTS = {
    "routing":["renewal_no_routing","renewal_immediate_loss","renewal_shuffled_complex"],
    "inference":["renewal_centered","renewal_shared","renewal_pointwise","renewal_reassigned"],
    "lifetimes":["renewal_native","renewal_uniform","renewal_shuffled",
                 "renewal_no_rna_prior","renewal_no_protein_prior"],
}
TESTS["inference_strict"] = TESTS["inference"] + [
    "renewal_reverse_regulon", "renewal_without_regulon", "renewal_without_pathway",
    "renewal_without_metabolic", "renewal_without_complex"]
TESTS["lifetimes_strict"] = TESTS["lifetimes"] + ["renewal_unshrunk"]


def select(entry,name,count):
    row, = [r for r in entry["records"] if r["comparison"] == name and r["draws"] == count]
    return row


def established(entry,name):
    checks = [select(entry,name,d) for d in entry["draws"]]
    return bool(checks) and all(r["lower_97_5"]>0 and min(r["omissions"])>0 for r in checks)


def decide(trials):
    passed = {site:trials[site]["primary"]["n"] >= 1000 for site in ASSAYS}
    eligible = all(passed.values())
    omits = [trials["Boston"]["omit"+str(j)] for j in [1,2,3]]
    plex = all(select(entry,"field",16384)["gain"]>0 for entry in omits)
    primary = {site:passed[site] and trials[site]["primary"]["draws"] == [16384,65536]
               and established(trials[site]["primary"],"field") for site in ASSAYS}
    mechanism = {key:eligible and all(established(t["primary"],name) for t in trials.values()
                                     for name in controls) for key,controls in TESTS.items()}
    return dict(eligible=passed,primary=primary,plex_omissions=plex,
                success=plex and all(primary.values()),mechanism=mechanism)


def shortened(row):
    d = {k:v for k,v in row.items() if k != "omissions"}
    return dict(**d,omission_min=min(row["omissions"]),omission_max=max(row["omissions"]))


def dump(path,rows):
    with path.open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    points,table,checks = [],[],{}
    trials = {}
    for site in ASSAYS:
        folder = root/site
        checks[site] = json.loads((folder/"verified.json").read_bytes())
        field = json.loads((folder/"field.json").read_bytes())
        names = field["names"]
        trials[site] = {}
        for key in checks[site]:
            record = json.loads((folder/(key+".json")).read_bytes())
            trials[site][key] = record
            with np.load(folder/(key+".npz")) as stored:
                metrics = {k:stored[k] for k in ("mae","mse","bias","pearson","direction")}
                alias = stored["alias"]
            for row in record["records"]:
                comparison = row["comparison"]
                if comparison in field["groups"] or comparison in ("zero","translation","rates","raw_1000"):
                    table.append(dict(site=site,panel=key,genes=record["n"],**shortened(row)))
            ids = set(range(len(field["labels"]))) if key=="primary" else {0}
            ids.update(names.index(r["winner"]) for r in record["records"]
                       if r["comparison"] in field["groups"] or r["comparison"] == "zero")
            for i in sorted(ids):
                m = {k:(float(v[i]) if np.isfinite(v[i]) else None) for k,v in metrics.items()}
                points.append(dict(site=site,panel=key,genes=record["n"],name=names[i],
                                   first_identical=names[alias[i]],**m))
    if (len(trials["Boston"]),len(trials["EMBL"])) != (18,5):
        raise ValueError("Incomplete panel set")
    summary = dict(study=658,forecast=LOCK,plan=PLAN,assays=ASSAYS,decision=decide(trials),
                   mechanism_controls=TESTS,panels={site:{k:dict(n=v["n"],distinct=v["distinct"],
                   draws=v["draws"],ties=v["ties"]["field"]) for k,v in t.items()}
                   for site,t in trials.items()},
                   primary_controls={site:[shortened(r) for r in t["primary"]["records"]
                       if r["comparison"] in set(sum(TESTS.values(),[]))|{"field","zero"}]
                       for site,t in trials.items()})
    save(root/"summary.json",summary)
    dump(root/"points.csv",points)
    dump(root/"comparisons.csv",table)
    save(root/"verification.json",{site:digest(root/site/"verified.json") for site in ASSAYS})
    print(json.dumps(summary["decision"],indent=2))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
