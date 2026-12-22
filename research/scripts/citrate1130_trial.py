"""Private study replay in four locked stages. Publish only aggregate errors and hashes."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from scripts import citrate1130 as model
from scripts.citrate1117 import digest_arrays, native, previous, sealed
from scripts.citrate1130 import prior


FRESH = {"Melbourne": ("ST003968", "AN006529", "Relative abundance", 8, 3),
         "Kentucky": ("ST004356", "AN007273", "area under the curve", 1, 9)}
CITRATE = "2026-12-22-validation-1106"


def channels(lab, family):
    if lab == "Melbourne":
        molecules = {"lactate": "D-Lactic acid", "pyruvate": "Pyruvic acid",
                     "malate": "Malic acid", "citrate": "Citric acid"}
        def name(key, i):
            return molecules[key] + (f"_C13-label-{i}" if i else "_C12 PARENT")
    else:
        def name(key, i):
            return {"lactate": "Lactate", "malate": "Malate"}.get(key, key) + f"_{i}"
    families = [("citrate", 7)] if family == "citrate" else [(family, 4), ("malate", 5)]
    return [name(key, i) for key, n in families for i in range(n)]


def group(lab, treatment):
    if lab == "Kentucky":
        return treatment if treatment == "13C Glc" else None
    if treatment.startswith("Unlabeled control_"):
        return None
    prefix, suffix = treatment.rsplit("_", 1)
    if int(suffix) not in (1, 2, 3):
        raise ValueError("Unexpected replicate")
    return prefix


def extract(table, roster, ids, keys):
    rows = [r for r in table if r["Metabolite"] in keys]
    if Counter(r["Metabolite"] for r in rows) != Counter(keys):
        raise ValueError("Missing or repeated nominal channel")
    if any(set(r) != set(roster) | {"Metabolite"} for r in rows):
        raise ValueError("Sample column mismatch")
    indexed = {r["Metabolite"]: r for r in rows}
    raw = np.array([[prior.number(indexed[k][s]) for k in keys] for s in ids])
    missing = ~np.isfinite(raw).all(1)
    negative = (raw < 0).any(1) & ~missing
    valid = ~(missing | negative)
    blocks = [raw] if len(keys) == 7 else np.split(raw, [4], axis=1)
    for block in blocks:
        valid &= block[:, 1:].sum(1) > 0
    profiles = np.column_stack([a[valid] / a[valid].sum(1, keepdims=True) for a in blocks])
    counts = dict(total=len(raw), valid=int(valid.sum()), missing=int(missing.sum()),
                  negative=int(negative.sum()), no_positive=int((~(missing | negative | valid)).sum()))
    return valid, profiles, counts


def read(lab, reserve, pins, include_citrate):
    sid, analysis, unit, count, repeats = FRESH[lab]
    path = reserve / "citrate" / sid / (analysis + ".mwtab")
    if previous.digest(path) != pins[sid]:
        raise ValueError("Archive changed")
    obj, = json.loads(path.read_bytes(), object_pairs_hook=native.unique_object)
    meta = obj["METABOLOMICS WORKBENCH"]
    if (meta["STUDY_ID"], meta["ANALYSIS_ID"], meta["VERSION"]) != (sid, analysis, "1"):
        raise ValueError("Unexpected study")
    table = obj["MS_METABOLITE_DATA"]
    factors = obj["SUBJECT_SAMPLE_FACTORS"]
    roster = {r["Sample ID"]: group(lab, r["Factors"]["Treatment"]) for r in factors}
    ids = [sample for sample in roster if roster[sample]]
    strata = np.array([roster[sample] for sample in ids])
    if (len(roster) != len(factors) or table["Units"] != unit or len(set(strata)) != count
            or set(Counter(strata).values()) != {repeats}):
        raise ValueError("Units or roster changed")
    fields = ["lactate", "pyruvate"] + (["citrate"] if include_citrate else [])
    return strata, {key: extract(table["Data"], roster, ids, channels(lab, key)) for key in fields}


def development(base, pins):
    for sid, (lab, *_) in previous.STUDIES.items():
        _, raw, groups, _ = native.read_tables(base / "2026-12-22-precision-1094",
                                               base / "2026-12-22-expansion-1079", sid)
        keep, x, y = previous.profiles(raw)
        yield lab, sid, x, y, groups[keep]
    for sid, (lab, *_) in prior.STUDIES.items():
        for key, (raw, groups) in prior.read(sid, base / CITRATE, pins[sid]).items():
            keep, x, y, _ = prior.screen(raw)
            yield lab, key, x, y, groups[keep]


def receipt(bank):
    return {name: digest_arrays([values]) for name, values in bank.items()}


def assemble(items):
    shared = [k for k in items[0][0] if all(k in bank for bank, *_ in items)]
    merged = {k: np.concatenate([bank[k] for bank, *_ in items]) for k in shared}
    truth, weights, strata = [np.concatenate(seq) for seq in list(zip(*items))[1:]]
    return merged, truth, weights/len(items), strata


def predictions(blocks, fits, tissue, base, pins, include_citrate):
    free, conditional, bundles = {}, {}, {}
    for lab, key, x, y, groups in blocks:
        fit = fits[lab]
        a = model.precursor_bank(x[:, :9], fit, lab == "McGill")
        free[key] = dict(rows=len(x), inputs=digest_arrays([x[:, :9]]), forecasts=receipt(a))
        if include_citrate:
            b = model.conditional_bank(x, fit, tissue, lab)
            conditional[key] = dict(inputs=digest_arrays([x]), forecasts=receipt(b))
            bundles.setdefault("development/" + lab, []).append(
                ((a, b), np.c_[1 - x[:, 9], y], prior.study_weights(groups),
                 np.array([key + "/" + str(g) for g in groups])))
    for lab in FRESH:
        groups, panel = read(lab, base / CITRATE, pins, include_citrate)
        for key in ("lactate", "pyruvate"):
            title = lab + "/" + key
            valid, x, counts = panel[key]
            a = model.precursor_bank(x, fits[lab], False) if len(x) else {}
            free[title] = dict(**counts, inputs=digest_arrays([valid, x]), forecasts=receipt(a))
            if not include_citrate:
                continue
            eligible, y, diagnostics = panel["citrate"]
            joint = valid & eligible
            keep = eligible[valid]
            truth = y[valid[eligible]]
            inputs = np.c_[x[keep], truth[:, 1:].sum(1)]
            b = model.conditional_bank(inputs, fits[lab], tissue, lab) if len(inputs) else {}
            conditional[title] = dict(citrate=diagnostics, complete=len(inputs), groups=len(set(groups[joint])),
                                      inputs=digest_arrays([joint, inputs]), forecasts=receipt(b))
            subsets = {"paired_" + key: joint & panel["lactate"][0] & panel["pyruvate"][0]}
            if key == "lactate":
                subsets["primary"] = joint
                if lab == "Melbourne":
                    subsets["explicit"] = joint & np.char.startswith(groups, "Labeled")
            for variant, mask in subsets.items():
                if not mask.any():
                    continue
                strata = groups[mask] if lab == "Melbourne" else np.arange(mask.sum())
                bank_a = {k: v[mask[valid]] for k, v in a.items()}
                bank_b = {k: v[mask[joint]] for k, v in b.items()}
                bundles[variant + "/" + lab] = [((bank_a, bank_b), truth[mask[joint]],
                                                   prior.study_weights(strata), strata)]
    return free, conditional, bundles


def score(bundles):
    scores = {}
    for task, column in (("precursors", 0), ("conditional", 1)):
        reports, pooled = {}, {"development": [], "primary": []}
        for name, rows in bundles.items():
            kind, lab = name.split("/")
            assembled = assemble([(banks[column], truth[:, column:], w, g) for banks, truth, w, g in rows])
            bank, truth, w, g = assembled
            report = model.evaluate(bank, truth, w, g)
            report.update(rows=len(w), units=len(set(g)))
            if kind in pooled:
                pooled[kind].append((bank, truth, w, np.full(len(w), lab)))
            if kind == "primary":
                report["eligible"] = bool(len(set(g)) >= 4 and len(w) >= (12 if lab == "Melbourne" else 5))
                report["passes"] = bool(report["eligible"] and (report["gain"] or 0.) >= .01
                                        and (report["min_gain"] or 0.) > 0)
            reports[name] = report
        for kind, entries in pooled.items():
            if len(entries) >= 2:
                reports[kind + "/shared"] = model.evaluate(*assemble(entries))
        scores[task] = dict(comparisons=reports,
                            robust=all(reports.get("primary/"+lab, {}).get("passes", False) for lab in FRESH))
    return scores


def run(folder, mode):
    if mode not in ("freeze", "precursors", "issue", "score"):
        raise ValueError("Unknown stage")
    base = folder.parents[1]
    catalog = Path("results/validation1106_sources.json")
    records = json.loads(catalog.read_text())["citrate"]["studies"]
    studies = {**prior.STUDIES, **{v[0]: (lab, *v[1:]) for lab, v in FRESH.items()}}
    pins = {k: next(r["sha256"] for r in records[k]["files"] if r["file"] == v[1] + ".mwtab")
            for k, v in studies.items()}
    blocks = list(development(base, pins))
    tissue = native.frozen_fit(base / "2026-12-22-precision-1094",
                               json.loads(Path("results/transfer1084_freeze.json").read_text()))
    fits = {lab: model.fit(blocks, lab) for lab in sorted({b[0] for b in blocks} | FRESH.keys())}
    sources = [Path(p) for p in (catalog, __file__, model.__file__, prior.__file__, previous.__file__,
                                 native.__file__, "scripts/citrate1117_audit.py", "scripts/citrate1080.py",
                                 "scripts/transfer1084_review.py", "docs/citrate1130_plan.md")]
    freeze = dict(code={p.name: previous.digest(p) for p in sources}, pins=pins,
                  fits={lab: fit[0] for lab, fit in fits.items()}, tissue=prior.fitted_digest(tissue))
    locked = sealed(folder, "freeze", freeze, mode == "freeze")
    if mode == "freeze":
        return freeze
    if mode != "precursors" and not (folder / "precursors.json").exists():
        raise ValueError("Issue precursor forecasts first")
    free, conditional, bundles = predictions(blocks, fits, tissue, base, pins, mode != "precursors")
    packet = dict(freeze=locked, entries=free)
    locked = sealed(folder, "precursors", packet, mode == "precursors")
    if mode == "precursors":
        return packet
    packet = dict(precursors=locked, entries=conditional)
    locked = sealed(folder, "issued", packet, mode == "issue")
    if mode == "issue":
        return packet
    scores = dict(issued=locked, **score(bundles))
    sealed(folder, "scores", scores, True)
    return scores


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
