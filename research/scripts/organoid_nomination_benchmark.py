"""Patient-separated development and follow-up nomination benchmarks."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from organoid_nomination import Nomination, folds, gaussian_risk, membership, similarities, targets
from organoid_fitness_score import patient_means


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    raw = (json.dumps(obj, allow_nan=False, sort_keys=True) + "\n").encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def source(folder, held_queries=False):
    with np.load(folder / "org_inputs.npz") as d:
        train = ~d["held"]
        patient = d["patient"][train]
        ids = sorted(set(patient))
        hids = sorted(set(d["patient"][~train]))
        axis = np.flatnonzero(~np.isin(np.arange(len(d["genes"])), d["panel"]))
        ex = patient_means(d["expr"][train], patient, ids).astype("f4")
        y = patient_means(d["y"], patient, ids).astype("f4")
        t = np.array([sorted(d["tissue"][train][patient == i])[0] for i in ids])
        data = dict(
            y=y, x=ex, t=t, patients=np.array(ids), genes=d["genes"], axis=axis, panel=d["panel"]
        )
        if held_queries:
            held = d["patient"][~train]
            data.update(
                qh=patient_means(d["expr"][~train], held, hids).astype("f4"),
                qt=np.array([sorted(d["tissue"][~train][held == i])[0] for i in hids]),
                qp=patient_means(np.load(folder / "org_pilot.npy"), held, hids).astype("f4"),
                hids=hids,
                held=held,
            )
        return data


def endpoints(ngene, nominees=96):
    return {
        f"{scale}_{event}": (
            scale == "standardized",
            nominees if event == "exact" else int(np.ceil(0.10 * ngene)),
        )
        for scale in ["raw", "standardized"]
        for event in ["exact", "decile"]
    }


def trained(d, index, query, qt, qp, axis, nominees=96):
    x = d["x"][index]
    y = d["y"][index]
    t = d["t"][index]
    m = Nomination(y)
    for arm in (["rna", "pilot"] if qp is not None else ["rna"]):
        w = similarities(
            x, query, t, qt, y[:, d["panel"]] if arm == "pilot" else None, qp if arm == "pilot" else None
        )
        for task, (s, k) in endpoints(len(axis), nominees).items():
            yield arm, task, m.components(x, query, t, qt, axis, w, s, k), m.ref[axis], m.sd[axis]


def train(args):
    d = source(args.folder)
    load = folds(d["patients"])
    records = {}
    axis = d["axis"]
    for i in range(5):
        keep = load != i
        v = ~keep
        for arm, task, bank, ref, sd in trained(
            d, keep, d["x"][v], d["t"][v], d["y"][v][:, d["panel"]], axis
        ):
            standard, k = endpoints(len(axis))[task]
            truth = targets(d["y"][v][:, axis], ref, sd, standard, k)
            tally = records.setdefault(arm, {}).setdefault(task, {})
            for name, scores in bank.items():
                tally.setdefault(name, []).extend((membership(scores, 96) * truth).sum(1).tolist())
    selected = {
        arm: {
            task: max(
                (n for n in methods if n.startswith(("empirical_", "indicator_0."))),
                key=lambda n: np.mean(methods[n]),
            )
            for task, methods in tasks.items()
        }
        for arm, tasks in records.items()
    }
    save(
        args.out,
        {
            "selected": selected,
            "development_hits": {
                arm: {task: {n: float(np.mean(v)) for n, v in ms.items()} for task, ms in tasks.items()}
                for arm, tasks in records.items()
            },
            "source_sha256": sha(args.folder / "org_inputs.npz"),
            "patients": len(load),
        },
    )


def summarize(counts, candidate, patients, tissues):
    actual = np.array(counts[candidate])
    rivals = {n: np.array(a) for n, a in counts.items() if n != candidate}
    best = max(rivals, key=lambda n: np.mean(rivals[n]))
    w = np.random.default_rng(74319).multinomial(
        len(actual), [1 / len(actual)] * len(actual), 4000
    ) / len(actual)
    rival = np.stack(list(rivals.values()))
    gain = w @ actual - (w @ rival.T).max(1)
    diff = actual - rivals[best]
    return dict(
        candidate=candidate,
        best_alternative=best,
        mean_hits=float(actual.mean()),
        best_alternative_hits=float(rivals[best].mean()),
        paired_95_reselect=np.quantile(gain, [0.025, 0.975]).tolist(),
        wins_ties_losses=[
            int(fn(diff).sum())
            for fn in (lambda x: x > 1e-6, lambda x: abs(x) <= 1e-6, lambda x: x < -1e-6)
        ],
        patient_gain_p10_p50_p90=np.quantile(diff, [0.10, 0.5, 0.90]).tolist(),
        patients=patients,
        by_tissue={
            t: {
                "patients": int(sum(tissues == t)),
                "candidate_mean_hits": float(actual[tissues == t].mean()),
                "best_overall_mean_hits": float(rivals[best][tissues == t].mean()),
            }
            for t in sorted(set(tissues))
        },
        hit_counts=counts,
    )


def retrospective(args):
    d = source(args.folder, held_queries=True)
    fit = json.loads(args.fit.read_text())
    axis = d["axis"]
    y = patient_means(np.load(args.folder / "org_truth.npy"), d["held"], d["hids"])
    out = {}
    truth = {}
    for arm, task, bank, ref, sd in trained(d, np.arange(len(d["x"])), d["qh"], d["qt"], d["qp"], axis):
        standard, k = endpoints(len(axis))[task]
        truth[task] = targets(y, ref, sd, standard, k)
        counts = {
            n: (membership(scores, 96) * truth[task]).sum(1).tolist() for n, scores in bank.items()
        }
        out.setdefault(arm, {})[task] = counts
    for arm in out:
        with np.load(args.folder / ("org_" + arm + ".npz")) as f:
            if not np.array_equal(f["genes"], d["genes"][axis]):
                raise ValueError("Gene labels differ")
            for name, arr in zip(f["methods"], f["predictions"]):
                pred = ref - patient_means(arr, d["held"], d["hids"]).astype("f4")
                for task, (standard, k) in endpoints(len(axis)).items():
                    loc = pred / sd if standard else pred
                    probability = gaussian_risk(loc, np.ones_like(sd) if standard else sd, k)
                    for prefix, score in [("published_point_", loc), ("published_risk_", probability)]:
                        out[arm][task][prefix + str(name)] = (
                            (membership(score, 96) * truth[task]).sum(1).tolist()
                        )
    res = {
        arm: {
            task: summarize(counts, fit["selected"][arm][task], d["hids"], d["qt"])
            for task, counts in tasks.items()
        }
        for arm, tasks in out.items()
    }
    save(args.out, res)


def external(args):
    d = source(args.folder)
    fit = json.loads(args.fit.read_text())
    with np.load(args.queries) as x:
        if not np.array_equal(x["genes"], d["genes"]):
            raise ValueError("Query expression gene axis differs")
        ids = ["ACH-002958", "ACH-003040"]
        idx = [x["ids"].tolist().index(i) for i in ids]
        q = x["expr"][idx]
        qt = x["tissue"][idx]
    with args.classes.open() as f:
        classes = {r["gene"]: r["category"] for r in csv.DictReader(f)}
    out = {
        "ids": ids,
        "fit_sha256": sha(args.fit),
        "classes_sha256": sha(args.classes),
        "queries_sha256": sha(args.queries),
        "arrays": {},
    }
    from predict_cell_fitness import organoid

    gene, pred = organoid(
        args.folder, dict(tpm=np.exp2(q) - 1, genes=d["genes"], tissues=qt), False, "registered"
    )
    lookup = {g: i for i, g in enumerate(gene)}
    bank_store = {}
    for label, window, k in [
        ("all", set(classes), 96),
        ("test", {g for g in classes if classes[g] == "Test_gene"}, 24),
    ]:
        axis = np.array([i for i in d["axis"] if d["genes"][i] in window])
        genes = d["genes"][axis]
        bank_store[label + "_genes"] = genes
        bank_store[label + "_classes"] = np.array([classes[g] for g in genes])
        for arm, task, bank, ref, sd in trained(d, np.arange(len(d["x"])), q, qt, None, axis, k):
            if not task.endswith("exact"):
                continue
            base = "standardized" if task.startswith("standardized") else "raw"
            point = ref - pred[:, [lookup[g] for g in genes]]
            loc = point / sd if base == "standardized" else point
            bank["registered_point"] = loc
            bank["registered_risk"] = gaussian_risk(
                loc, np.ones_like(sd) if base == "standardized" else sd, k
            )
            bank_store[label + "_ref"] = ref
            bank_store[label + "_sd"] = sd
            key = label + "_" + base
            bank_store[key + "_scores"] = np.stack(list(bank.values())).astype("f4")
            out["arrays"][key] = {
                "methods": list(bank),
                "selected": fit["selected"][arm][task],
                "budget": k,
                "genes": len(axis),
            }
    np.savez_compressed(args.arrays, **bank_store)
    out["predictions_sha256"] = sha(args.arrays)
    save(args.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(required=True)
    for n, fn, fields in [
        ("train", train, ["folder", "out"]),
        ("retrospective", retrospective, ["folder", "fit", "out"]),
        ("external", external, ["folder", "fit", "queries", "classes", "arrays", "out"]),
    ]:
        q = subs.add_parser(n)
        q.set_defaults(func=fn)
        for field in fields:
            q.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    args.func(args)
