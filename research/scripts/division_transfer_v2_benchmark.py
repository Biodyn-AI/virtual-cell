"""Freeze source clocks, generate forecasts without outcomes as inputs, and score external cells."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import fisk, gamma, qmc

from division_transfer_v2_model import division_probability, duration_model, landmarks
from kinase_division import auc
from lineage_clock_h9 import cycles


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, content):
    encoded = (json.dumps(content, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(encoded, mtime=0) if path.suffix == ".gz" else encoded)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def repack(model):
    return tuple((tuple(mu), tuple(map(tuple, cov))) for mu, cov in model)


def history_vector(completed, elapsed):
    stage = len(completed)
    return np.r_[
        stage == 1,
        stage == 2,
        np.log1p(sum(completed) + elapsed),
        [np.log1p(elapsed) * (stage == p) for p in range(3)],
        np.log1p(list(completed) + [0] * (2 - stage)),
    ]


def features(groups):
    phases = np.concatenate(list(groups.values()))
    return [(p, e, y) for row in phases for p, e, y in landmarks(row)]


def logistic_fit(records, penalty):
    x = np.array([history_vector(p, e) for p, e, _ in records])
    y = np.array([y for _, _, y in records])
    mean, scale = x.mean(0), np.maximum(x.std(0), 0.01)
    x = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    ridge = np.r_[0, np.full(x.shape[1] - 1, penalty)]

    def loss(b):
        score = x @ b
        return (np.logaddexp(0, score) - y * score).sum() + (ridge * b**2).sum() / 2, x.T @ (
            expit(score) - y
        ) + ridge * b

    opt = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise ValueError(opt.message)
    return [x.tolist() for x in (mean, scale, opt.x)]


def logistic_predict(model, x):
    mean, scale, beta = map(np.asarray, model)
    return expit(beta[0] + ((x - mean) / scale) @ beta[1:])


def freeze(args):
    groups = {}
    for row in cycles(args.chao, False) + cycles(args.chao, True):
        d = row["durations"]
        groups.setdefault(row["line"], []).append([d[0], d[1], d[2] + d[3]])
    groups = {k: np.array(v) for k, v in groups.items()}
    errors, logistic_errors = {}, {}
    for held in sorted(groups):
        train = {k: v for k, v in groups.items() if k != held}
        test = features({held: groups[held]})
        keys = sorted({(p, round(e, 7)) for p, e, _ in test})
        y = np.array([y for _, _, y in test])
        train_rows = features(train)
        for mixture in (False, True):
            for corr in (0, 0.5, 1):
                model = duration_model(train, mixture, corr)
                pred = {k: division_probability(model, *k) for k in keys}
                values = np.array([pred[(p, round(e, 7))] for p, e, _ in test])
                errors.setdefault((mixture, corr), {})[held] = np.mean((values - y) ** 2)
        for penalty in (1, 10, 100):
            model = logistic_fit(train_rows, penalty)
            values = logistic_predict(model, np.array([history_vector(p, e) for p, e, _ in test]))
            logistic_errors.setdefault(penalty, {})[held] = np.mean((values - y) ** 2)
    best = min(errors, key=lambda k: np.mean(list(errors[k].values())))
    penalty = min(logistic_errors, key=lambda k: np.mean(list(logistic_errors[k].values())))
    shape, _, scale = fisk.fit(np.concatenate(list(groups.values())).sum(1), floc=0)
    source = {
        "source_sha256": {str(p.name): digest(p) for p in (args.chao, args.release)},
        "groups": {k: v.tolist() for k, v in groups.items()},
        "validation": {str(k): v for k, v in errors.items()},
        "logistic_validation": logistic_errors,
        "selected": best,
        "selected_model": duration_model(groups, *best),
        "independent": duration_model(groups, False, 0),
        "logistic": logistic_fit(features(groups), penalty),
        "hill": [shape, scale],
        "old_gamma": read(args.release)["laws"]["gamma"],
        "predictor_sha256": digest(Path(__file__).with_name("division_transfer_v2_model.py")),
    }
    write(args.out, source)


def cached_rows(path, target_sheet):
    # Read the authors' cached results. No spreadsheet calculation or macros are required.
    with ZipFile(path) as z:
        shared = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheets = ET.fromstring(z.read("xl/workbook.xml")).find("{*}sheets")
        rel = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        sheet = next(x for x in sheets if x.get("name") == target_sheet)
        target = rel[
            sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        ]
        root = ET.fromstring(z.read(target.lstrip("/") if target.startswith("/") else "xl/" + target))
        out = {}
        for row in root.findall(".//{*}sheetData/{*}row"):
            cells = {}
            for cell in row.findall("{*}c"):
                col = re.match("[A-Z]+", cell.get("r")).group()
                val = cell.findtext("{*}v")
                if val not in (None, ""):
                    kind = cell.get("t")
                    cells[col] = (
                        shared[int(val)]
                        if kind == "s"
                        else (val if kind in ("str", "e", "b") else float(val))
                    )
            out[int(row.get("r"))] = cells
    return out


def recipient(path, assay):
    rows = cached_rows(path, "Analysis" if assay == "FUCCI" else "Common analysis")
    if assay == "FUCCI":
        specs = [(46, 59, 62, 47)]
        cols = [k for k, v in rows[46].items() if str(v).isdigit() and len(str(v)) >= 6]
    else:
        specs = [(3, 7 + 5 * i, 10 + 5 * i, 3) for i in range(5)]
        cols = [k for k, v in rows[3].items() if isinstance(v, float)]
    for id_row, first, total_row, group_row in specs:
        for k in cols:
            d = [rows[j].get(k) for j in range(first, first + 3)]
            total = rows[total_row].get(k)
            if not all(isinstance(v, (int, float)) and v > 0 for v in [*d, total]):
                continue
            if abs(sum(d) - total) > 0.20:
                raise ValueError("Phase times do not sum to reported cycle duration")
            yield f"{rows[id_row][k]}/{first}", str(rows[group_row][k]), d


def empirical(durations, stage, elapsed):
    keep = durations[:, stage] > elapsed + 1e-7
    if not keep.any():
        elapsed = durations[:, stage].max()
        keep = durations[:, stage] >= elapsed - 1e-7
    return float(np.mean(durations[keep, stage:].sum(1) <= elapsed + 2 + 1e-7))


def neighbors(distance, y, n=30):
    keep = (
        distance
        <= np.partition(distance, min(n - 1, len(distance) - 1))[min(n - 1, len(distance) - 1)] + 1e-9
    )
    return float((np.sum(y[keep]) + 0.5) / (keep.sum() + 1))


class Competitors:
    def __init__(self, source):
        groups = {k: np.array(v) for k, v in source["groups"].items()}
        records = features(groups)
        self.selected, self.independent = [repack(source[k]) for k in ("selected_model", "independent")]
        self.logistic, self.hill = source["logistic"], source["hill"]
        self.d = np.concatenate(list(groups.values()))
        self.t = self.d.sum(1)[:, None]
        self.stages, self.ages, self.y = map(np.array, zip(*[(len(p), e, y) for p, e, y in records]))
        self.x = np.array([history_vector(p, e) for p, e, _ in records])
        self.scale = np.maximum(self.x.std(0), 0.1)
        u = qmc.Sobol(4, scramble=True, seed=893).random_base2(15)
        laws = source["old_gamma"]
        phases = np.array(
            [
                gamma.ppf(u[:, i], laws[n]["shape"], scale=laws[n]["scale"]) / 12
                for i, n in enumerate(("G1", "S", "G2", "M"))
            ]
        )
        self.release = np.column_stack([phases[0], phases[1], phases[2] + phases[3]])

    def predict(self, p, e):
        stage, age, x = len(p), sum(p) + e, history_vector(p, e)
        mask = self.stages == stage
        shape, scale = self.hill
        hill = 1 - (1 + (age / scale) ** shape) / (1 + ((age + 2) / scale) ** shape)
        return {
            "phase_history_model": division_probability(self.selected, p, e),
            "independent_stages": division_probability(self.independent, p, e),
            "prevalence": self.y.mean(),
            "phase_prevalence": self.y[mask].mean(),
            "age_hill": hill,
            "age_survival": empirical(self.t, 0, age),
            "phase_neighbors": neighbors(abs(self.ages[mask] - e), self.y[mask]),
            "history_neighbors": neighbors(
                np.sum(((self.x[mask] - x) / self.scale) ** 2, axis=1), self.y[mask]
            ),
            "empirical_stages": empirical(self.d, stage, e),
            "history_logistic": logistic_predict(self.logistic, x),
            "release_gamma": empirical(self.release, stage, e),
        }


def forecast(args):
    methods = Competitors(read(args.freeze))
    reports = []
    events = []
    cache = {}
    for cell, group, d in recipient(args.workbook, args.assay):
        for p, e, y in landmarks(d):
            key = (p, round(e, 7))
            visit = f"{cell}@{sum(p)+e:.4f}"
            if key not in cache:
                cache[key] = methods.predict(*key)
            reports.append(
                {"cell": cell, "group": group, "phase": len(p), "visit": visit, "pred": cache[key]}
            )
            events.append([visit, y])
    if not reports or len({r["visit"] for r in reports}) != len(reports):
        raise ValueError("Missing or duplicated receiving visits")
    write(
        args.out,
        {
            "forecasts": reports,
            "source_sha256": digest(args.freeze),
            "workbook_sha256": digest(args.workbook),
        },
    )
    write(args.events, events)


def score(args):
    r = read(args.predictions)["forecasts"]
    events = dict(read(args.events))
    y = np.array([events[row["visit"]] for row in r])
    names = sorted(r[0]["pred"])
    p = np.array([[row["pred"][n] for n in names] for row in r])
    groups = np.array([row["group"] for row in r])
    ids = np.unique(groups)
    loss = (p - y[:, None]) ** 2
    main = names.index("phase_history_model")
    mean = loss.mean(0)
    best = min((i for i in range(len(names)) if i != main), key=mean.__getitem__)
    sums = np.array([loss[groups == g].sum(0) for g in ids])
    counts = np.array([(groups == g).sum() for g in ids])
    j = np.random.default_rng(721).integers(len(ids), size=(5000, len(ids)))
    draws = sums[j].sum(1) / counts[j].sum(1)[:, None]
    cell_ids = np.array([row["cell"] for row in r])
    cell_loss = np.mean([loss[cell_ids == cell].mean(0) for cell in np.unique(cell_ids)], axis=0)
    metrics = {}
    for i, n in enumerate(names):
        prob = np.clip(p[:, i], 1e-6, 1 - 1e-6)
        metrics[n] = {
            "brier": mean[i],
            "cell_weighted_brier": cell_loss[i],
            "logloss": -np.mean(y * np.log(prob) + (1 - y) * np.log1p(-prob)),
            "auc": auc(y, p[:, i]),
            "predicted_rate": p[:, i].mean(),
            "brier_by_phase": [
                loss[np.array([row["phase"] for row in r]) == stage, i].mean() for stage in range(3)
            ],
        }
    write(
        args.out,
        {
            "visits": len(r),
            "cells": len(set(cell_ids)),
            "groups": len(ids),
            "events": int(y.sum()),
            "metrics": metrics,
            "best_competitor": names[best],
            "gain_over_best": mean[best] - mean[main],
            "cluster_ci": np.quantile(draws[:, best] - draws[:, main], [0.025, 0.975]).tolist(),
            "predictions_sha256": digest(args.predictions),
            "events_sha256": digest(args.events),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, runner, inputs in [
        ("freeze", freeze, ["chao", "release", "out"]),
        ("forecast", forecast, ["freeze", "workbook", "out", "events"]),
        ("score", score, ["predictions", "events", "out"]),
    ]:
        cmd = commands.add_parser(name)
        cmd.set_defaults(run=runner)
        for field in inputs:
            cmd.add_argument("--" + field, type=Path, required=True)
        if runner is forecast:
            cmd.add_argument("--assay", choices=["FUCCI", "H2A"], required=True)
    args = parser.parse_args()
    args.run(args)
