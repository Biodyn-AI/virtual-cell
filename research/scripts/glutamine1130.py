"""One-way predictions of full glutamine-tracer profiles across public studies."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor

from scripts import citrate1130 as model
from scripts.citrate1117 import digest_arrays, native, names, number, previous, sealed, study_weights
from scripts.citrate1130_trial import CITRATE, assemble, receipt


STUDIES = {
    "ST000504": ("Mayo", "AN000773", "% enrichment", 6),
    "ST000507": ("Mayo", "AN000776", "% enrichment", 16),
    "ST001025": ("Mayo", "AN001682", "Enrichment", 12),
    "ST002586": ("McGill", "AN004258", "intensity", 12),
    "ST002587": ("McGill", "AN004259", "intensity", 20),
    "ST004411": ("UCSF", "AN007377", "Peak Area", 18),
    "ST000147": ("Michigan", "AN000233", "Area", 6),
    "ST000282": ("Michigan", "AN000449", "Area", 11),
}
LABS = sorted({entry[0] for entry in STUDIES.values()})


def keys(sid, metabolite):
    lab = STUDIES[sid][0]
    n = {"aspartate": 5, "malate": 5, "glutamate": 6, "citrate": 7}[metabolite]
    if lab == "McGill":
        if metabolite == "aspartate":
            last = "AsparticM+4" if sid == "ST002586" else "Aspartic M+4"
            return ["Aspartic (418_390)", "Aspartic M+1", "Aspartic M+2", "Aspartic M+3", last]
        if metabolite == "glutamate":
            return ["Glutamic (432_330)"] + [f"Glutamic m+{i}" for i in range(1, n)]
        return names(sid)[4:9] if metabolite == "malate" else names(sid)[9:16]
    if lab == "Mayo":
        prefix = metabolite.title() + (" istopomer" if sid == "ST000504" else "")
        return [prefix + " M0"] + [f"{prefix} M+{i}" for i in range(1, n)]
    if lab == "Michigan":
        prefix = "Citrate or Isocitrate" if metabolite == "citrate" else metabolite.title()
        return [prefix] + [f"{prefix}_13C_{i}" for i in range(1, n)]
    formula = {"aspartate": "C4H7NO4", "glutamate": "C5H9NO4", "malate": "C4H6O5", "citrate": "C6H8O7"}
    prefix = metabolite + "_" + formula[metabolite]
    suffix = "_13C" if metabolite == "aspartate" else ""
    return [prefix + "_C12 PARENT" + suffix] + [f"{prefix}_C13-label-{i}" for i in range(1, n)]


def group(sid, f):
    if sid == "ST000504":
        return "cells" if f["Treatment Factor"] == "cells" else None
    if sid == "ST000507":
        return f["Time (incubation)"]
    if sid == "ST001025":
        return f["Grouping"] if f["Sample type"] == "Cells" and f["Grouping"].endswith(" GLN") else None
    if sid == "ST000147":
        return f["Cell type"] if f["Treatment"] == "13C glutamine labeled" and f["Harvest"] == "cells" else None
    if sid == "ST000282":
        return f["Cell line"].strip() if f["13C Label"] == "Glutamine" else None
    if sid == "ST004411":
        return f["Genotype"] + "/" + f["Treatment"] if f["Tracer"] == "13C_glutamine" else None
    return f["Treatment"] if "C13 Glutamine 60min" in f["Treatment"] else None


def read(sid, root, pin):
    _, analysis, unit, expected = STUDIES[sid]
    path = root / "citrate" / sid / (analysis + ".mwtab")
    if previous.digest(path) != pin:
        raise ValueError("Archive changed")
    obj, = json.loads(path.read_bytes(), object_pairs_hook=native.unique_object)
    meta = obj["METABOLOMICS WORKBENCH"]
    if (meta["STUDY_ID"], meta["ANALYSIS_ID"], meta["VERSION"]) != (sid, analysis, "1"):
        raise ValueError("Wrong assay")
    table = obj["MS_METABOLITE_DATA"]
    factors = obj["SUBJECT_SAMPLE_FACTORS"]
    roster = {r["Sample ID"]: group(sid, r["Factors"]) for r in factors}
    ids = [sample for sample in roster if roster[sample]]
    if table["Units"] != unit or len(roster) != len(factors) or len(ids) != expected:
        raise ValueError(f"{sid} unexpected roster")
    blocks = {}
    for family in ("aspartate", "malate", "glutamate", "citrate"):
        labels = keys(sid, family)
        rows = [r for r in table["Data"] if r["Metabolite"] in labels]
        if (Counter(r["Metabolite"] for r in rows) != Counter(labels)
                or any(set(r) != set(roster) | {"Metabolite"} for r in rows)):
            raise ValueError(f"{sid} {family} channel or key mismatch")
        index = {r["Metabolite"]: r for r in rows}
        blocks[family] = np.array([[number(index[k][s]) for k in labels] for s in ids])
    return np.array([roster[s] for s in ids]), blocks


def profiles(groups, blocks, task):
    key = "malate" if task == "citrate" else "aspartate"
    arrays = [blocks[key], blocks["glutamate"], blocks[task]]
    raw = np.column_stack(arrays)
    missing = ~np.isfinite(raw).all(1)
    negative = (raw < 0).any(1) & ~missing
    valid = ~(missing | negative)
    for a in arrays:
        valid &= a[:, 1:].sum(1) > 0
    a, b, y = [z[valid] / z[valid].sum(1, keepdims=True) for z in arrays]
    qc = dict(rows=len(groups), valid=len(a), groups=len(set(groups[valid])), missing=int(missing.sum()),
              negative=int(negative.sum()), no_positive=int((~(missing | negative | valid)).sum()))
    return (np.c_[a, b], y, groups[valid]), qc


def sources(blocks, holdout, task):
    return {sid: row for sid, row in blocks.items() if STUDIES[sid][0] != holdout and len(row[0])
            and (task == "malate" or STUDIES[sid][0] != "Michigan")}


def weights(blocks):
    counts = Counter(STUDIES[sid][0] for sid in blocks)
    return {sid: study_weights(g) / (len(counts) * counts[STUDIES[sid][0]])
            for sid, (_, _, g) in blocks.items()}


def priors(x, task):
    a, b = x[:, :5], x[:, 5:]
    if task == "malate":
        keep = np.arange(6)/5
        return a, b[:, :-1]*(1-keep[:-1]) + b[:, 1:]*keep[1:]
    total = a[:, 3:5].sum(1)
    mix = np.divide(a[:, 3], total, out=np.full(len(a), .5), where=total > 0)
    right = np.pad(b, ((0, 0), (0, 1)))
    left = np.pad(a, ((0, 0), (0, 2)))
    return left + mix[:, None]*(right-left), right


def project(a):
    threshold = ((np.sort(a, axis=1)[:, ::-1].cumsum(1)-1)/np.arange(1, a.shape[1]+1)).max(1)
    return np.maximum(a-threshold[:, None], 0.)


def predict(x, y, w, query, task):
    train = priors(x, task)[0]
    prior, right = priors(query, task)
    n = y.shape[1]
    left = np.pad(query[:, :5], ((0, 0), (0, n-5)))
    center = w @ y
    f, q = np.sqrt(x/2), np.sqrt(query/2)
    gram, distance = cdist(f, f, "sqeuclidean"), cdist(q, f, "sqeuclidean")
    targets = np.c_[y-train, y-center, y-np.roll(train, 1, axis=1)]
    updates = [np.exp(-distance/h) @ np.linalg.solve(np.exp(-gram/h) + np.diag(.02/w), targets)
               for h in (.04, .4)]
    residual, centered, rotated = np.split(np.mean(updates, axis=0), 3, axis=1)
    linear = np.linalg.solve(f.T @ (w[:, None]*f) + .001*np.eye(f.shape[1]), f.T @ (w[:, None]*(y-center)))
    trees = ExtraTreesRegressor(n_estimators=256, min_samples_leaf=2, random_state=1130, n_jobs=1)
    trees.fit(f, y, sample_weight=w)
    bank = dict(new=project(prior+residual), chemistry=prior, glutamate=right, equal=(left+right)/2,
                zero=np.broadcast_to(np.eye(n)[0], prior.shape), mean=np.broadcast_to(center, prior.shape),
                nearest=y[np.argsort(distance, axis=1)[:, :5]].mean(1), linear=project(center+q@linear),
                trees=trees.predict(q), kernel=project(center+centered),
                rotated=project(np.roll(prior, 1, axis=1)+rotated))
    if task == "citrate":
        bank["malate"] = left
    model.validate(bank, np.ones(len(query)))
    return bank


def issue(raw, task):
    blocks, coverage, issued, held = {}, {}, {}, {}
    for sid, (groups, arrays) in raw.items():
        blocks[sid], coverage[sid] = profiles(groups, arrays, task)
    for lab in LABS:
        training = sources(blocks, lab, task)
        source_x, source_y, _ = [np.concatenate(v) for v in zip(*training.values())]
        w = np.concatenate(list(weights(training).values()))
        targets = {s: row for s, row in blocks.items() if STUDIES[s][0] == lab and len(row[0])}
        summary = dict(source=list(training), train_hash=digest_arrays([source_x, source_y, w]),
                       rows=len(w), forecasts={})
        held[lab] = []
        for sid, (query, truth, groups) in targets.items():
            bank = predict(source_x, source_y, w, query, task)
            summary["forecasts"][sid] = dict(inputs=digest_arrays([query]), bank=receipt(bank))
            strata = np.array([sid + "/" + g for g in groups])
            held[lab].append((bank, truth, study_weights(groups), strata))
        issued[lab] = summary
    return dict(coverage=coverage, training=issued), held


def score(packet, held, task):
    aggregate, entries = [], {}
    required = set(LABS) - ({"Michigan"} if task == "citrate" else set())
    eligible = all(2*c["valid"] >= c["rows"] for sid, c in packet["coverage"].items()
                   if STUDIES[sid][0] in required)
    for lab, rows in held.items():
        if rows:
            bank, truth, w, strata = assemble(rows)
            entries[lab] = model.evaluate(bank, truth, w, strata)
            if lab in required:
                aggregate.append((bank, truth, w, np.full(len(w), lab)))
    if not aggregate:
        return dict(eligible=False, robust=False, entries=entries)
    pooled = model.evaluate(*assemble(aggregate))
    robust = (eligible and (pooled["gain"] or 0.) >= .01 and (pooled["min_gain"] or 0.) > 0
              and all(entries[k]["loss"]["new"] < entries[k]["loss"][entries[k]["best"]] for k in required))
    return dict(eligible=eligible, robust=bool(robust), entries=entries, pooled=pooled)


def run(folder, mode):
    if mode not in ("freeze", "issue", "score"):
        raise ValueError("Unknown stage")
    catalog = Path("results/validation1106_sources.json")
    records = json.loads(catalog.read_text())["citrate"]["studies"]
    pins = {k: next(r["sha256"] for r in records[k]["files"] if r["file"] == v[1] + ".mwtab")
            for k, v in STUDIES.items()}
    files = [Path(p) for p in (catalog, __file__, model.__file__, "scripts/citrate1130_trial.py",
                               "scripts/citrate1117.py", "scripts/citrate1117_audit.py",
                               "scripts/precision1094.py", "scripts/transfer1084.py", "docs/glutamine1130_plan.md")]
    freeze = dict(code={p.name: previous.digest(p) for p in files}, pins=pins)
    locked = sealed(folder, "glutamine_freeze", freeze, mode == "freeze")
    if mode == "freeze":
        return freeze
    raw = {s: read(s, folder.parents[1] / CITRATE, pin) for s, pin in pins.items()}
    packet, held = dict(freeze=locked), {}
    for task in ("malate", "citrate"):
        packet[task], held[task] = issue(raw, task)
    locked = sealed(folder, "glutamine_issued", packet, mode == "issue")
    if mode == "issue":
        return packet
    scores = dict(issued=locked, **{task: score(packet[task], held[task], task) for task in held})
    sealed(folder, "glutamine_scores", scores, True)
    return scores


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
