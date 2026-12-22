"""Score previously sealed RNA-only nominations on the two native minipool assays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from organoid_nomination import membership
from organoid_nomination_benchmark import save, sha


def control_map(scores, reference, classes):
    source = []
    target = []
    for category in ("Positive_control", "Negative_control"):
        mask = (classes == category) & np.isfinite(scores) & np.isfinite(reference)
        if mask.sum() < 2:
            raise ValueError("Too few control genes for anchoring")
        source.append(np.median(scores[mask]))
        target.append(np.median(reference[mask]))
    if source[1] <= source[0] or target[1] <= target[0]:
        raise ValueError("Reversed positive/negative controls")
    slope = (target[1] - target[0]) / (source[1] - source[0])
    offset = target[0] - source[0] * slope
    return offset + slope * scores, float(offset), float(slope)


def quantify(scores, truth, classes, budget):
    picks = membership(scores, budget)
    positive = membership(truth[None, :], budget)[0]
    hits = picks * positive
    return {
        "hits": hits.sum(1).tolist(),
        "selected_by_category": {c: picks[:, classes == c].sum(1).tolist() for c in np.unique(classes)},
        "hits_by_category": {c: hits[:, classes == c].sum(1).tolist() for c in np.unique(classes)},
    }


def run(args):
    seal = json.loads(args.seal.read_text())
    if sha(args.arrays) != seal["predictions_sha256"]:
        raise ValueError("Prediction archive does not match its freeze")
    with args.native.open() as f:
        measures = {r["ScreenID"]: r for r in csv.DictReader(f)}
    with args.repeat.open() as f:
        paired = {}
        for r in csv.DictReader(f):
            if r["DepMap ID"] not in seal["ids"]:
                continue
            key = (r["DepMap ID"], r["Gene"])
            if key in paired:
                raise ValueError("Duplicate genomewide comparison gene")
            paired[key] = (float(r["Genome-wide Dependency"]), float(r["Minipool Dependency"]))
    out = {}
    with np.load(args.arrays) as a:
        allg = a["all_genes"]
        allref = a["all_ref"]
        categories = a["all_classes"]
        for j, model in enumerate(seal["ids"]):
            screen = str(int(model.split("-")[-1])) + "_Org_Nat_SF_Dome"
            native = measures[screen]
            values = np.array([float(native[g]) for g in allg])
            repeat = np.array([paired.get((model, g), (np.nan, np.nan))[0] for g in allg])
            provided = np.array([paired.get((model, g), (np.nan, np.nan))[1] for g in allg])
            ok = np.isfinite(provided)
            mapped, offset, slope = control_map(values, allref, categories)
            repeat_mapped, roff, rsl = control_map(repeat, allref, categories)
            sample = {
                "screen": screen,
                "author_control_affine": dict(offset=offset, slope=slope),
                "genomewide_control_affine": dict(offset=roff, slope=rsl),
                "matched_repeat_genes": int(ok.sum()),
                "paired_table_minipool_vs_main_correlation": float(
                    np.corrcoef(provided[ok], values[ok])[0, 1]
                ),
                "groups": {},
            }
            ix = {g: i for i, g in enumerate(allg)}
            for key, desc in seal["arrays"].items():
                label, scale = key.split("_")
                genes = a[label + "_genes"]
                take = np.array([ix[g] for g in genes])
                ref = a[label + "_ref"]
                sd = a[label + "_sd"] if scale == "standardized" else 1.0
                classes = a[label + "_classes"]
                pred = a[key + "_scores"][:, j]
                budget = desc["budget"]
                methods = desc["methods"]
                candidate = methods.index(desc["selected"])
                group = {
                    "budget": budget,
                    "genes": len(genes),
                    "candidate": desc["selected"],
                    "methods": methods,
                }
                for suffix, truth, genome in [
                    ("author", values, repeat),
                    ("control_anchored", mapped, repeat_mapped),
                ]:
                    delta = (ref - truth[take]) / sd
                    gdelta = (ref - genome[take]) / sd
                    stats = quantify(pred, delta, classes, budget)
                    best = max(
                        (i for i in range(len(methods)) if i != candidate),
                        key=lambda i: stats["hits"][i],
                    )
                    stats.update(
                        candidate_hits=stats["hits"][candidate],
                        best_rival=methods[best],
                        best_rival_hits=stats["hits"][best],
                        chance=budget**2 / len(genes),
                    )
                    mask = np.isfinite(gdelta) & np.isfinite(delta)
                    measured = quantify(
                        np.vstack([pred[:, mask], gdelta[mask]]), delta[mask], classes[mask], budget
                    )
                    stats["same_model_genomewide_reference"] = {
                        "available_genes": int(mask.sum()),
                        "repeat_hits": measured["hits"][-1],
                        "candidate_hits_same_axis": measured["hits"][candidate],
                        "best_rna_hits_same_axis": max(measured["hits"][:-1]),
                        "chance": budget**2 / int(mask.sum()),
                    }
                    group[suffix] = stats
                sample["groups"][key] = group
            out[model] = sample
    save(
        args.out,
        {
            "predictions_sha256": seal["predictions_sha256"],
            "native_sha256": sha(args.native),
            "repeat_sha256": sha(args.repeat),
            "models": out,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["seal", "arrays", "native", "repeat", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
