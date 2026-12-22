"""Freeze and evaluate forecasts of 24-hour metabolic labeling from six-hour observations."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from external_rna_v2 import sha
from metabolic_lactate_isotope import isotope_fractions, read_mid, simplex
from vhcell.landmark_transfer import fit_landmark_transfer, group_folds


METABOLITES = {"Cit": slice(0, 7), "Fum": slice(7, 12), "Mal": slice(12, 17)}
CANDIDATES = ("shared_landmark", "shared_change", "history_selected_shared")


def project_profiles(values, metabolites=METABOLITES):
    return np.hstack([simplex(values[:, block]) for block in metabolites.values()])


def profile_distance(estimate, truth, metabolites=METABOLITES):
    return np.column_stack([0.5 * abs(estimate[:, s] - truth[:, s]).sum(axis=1)
                            for s in metabolites.values()])


def grouped_losses(groups, errors):
    labels = np.unique(groups)
    return labels, np.stack([errors[groups == label].mean(axis=0) for label in labels])


def carbon_transitions(early, late, query, penalty, metabolites=METABOLITES):
    """Fit one nonnegative mass-conserving label transition per metabolite."""
    profiles = []
    for block in metabolites.values():
        x, y = early[:, block], late[:, block]
        identity = np.eye(x.shape[1])
        gram = x.T @ x / len(x) + penalty * identity
        cross = x.T @ y / len(x) + penalty * identity
        step = 1 / max(np.linalg.eigvalsh(gram)[-1], 1e-12)
        transition = identity
        previous = transition
        for i in range(250):
            point = transition + i / (i + 3) * (transition - previous)
            previous, transition = transition, simplex(point - step * (gram @ point - cross))
        profiles.append(query[:, block] @ transition)
    return np.hstack(profiles)


def reference_forecasts(x, y, q, metabolites=METABOLITES):
    average = y.mean(axis=0)
    yield "historical_mean", "fixed", np.broadcast_to(average, q.shape)
    yield "early_carry", "fixed", q
    shifted = q + (y - x).mean(axis=0)
    yield "historical_drift", "fixed", project_profiles(shifted, metabolites)
    for weight in (0, 0.25, 0.5, 0.75, 1):
        yield "shrunk_drift", str(weight), project_profiles(weight * shifted + (1 - weight) * average, metabolites)
    scale = np.maximum(x.std(axis=0), 1e-8)
    historical, new = (x - x.mean(axis=0)) / scale, (q - x.mean(axis=0)) / scale
    distances = ((new[:, None, :] - historical[None, :, :]) ** 2).sum(axis=2)
    order = np.argsort(distances, kind="stable")
    gram = historical.T @ historical
    for changes in (False, True):
        targets = y - x if changes else y
        anchor = q if changes else 0
        for penalty in (0.001, 0.01, 0.1, 1, 10, 100):
            coef = np.linalg.solve(gram + np.eye(gram.shape[0]) * penalty * x.shape[1],
                                   historical.T @ (targets - targets.mean(axis=0)))
            name = "change_ridge" if changes else "levels_ridge"
            yield name, str(penalty), project_profiles(anchor + targets.mean(axis=0) + new @ coef, metabolites)
        for k in (1, 3, 5, 10):
            name = "change_neighbors" if changes else "levels_neighbors"
            yield name, str(k), project_profiles(anchor + targets[order[:, :k]].mean(axis=1), metabolites)
    for penalty in (0.0, 0.001, 0.01, 0.1, 1.0):
        yield "carbon_transition", str(penalty), carbon_transitions(x, y, q, penalty, metabolites)


def shared_forecasts(x, y, groups, q, save_dir=None, tracer=None, metabolites=METABOLITES):
    outputs = {}
    for name in CANDIDATES[:2]:
        changes = name == "shared_change"
        model = fit_landmark_transfer(x, y - x if changes else y, groups)
        outputs[name] = project_profiles(model.predict(q) + (q if changes else 0), metabolites)
        if save_dir is not None:
            model.save(save_dir / f"{tracer}_{name}_fit.npz")
    return outputs


def fit_and_predict(x, y, groups, q, folder, tracer, metabolites=METABOLITES):
    loss = {}
    folds = group_folds(groups)
    for fold in np.unique(folds):
        test = folds == fold
        historical = ~test
        bank = list(reference_forecasts(x[historical], y[historical], x[test], metabolites))
        bank += [(k, "fixed", v) for k, v in shared_forecasts(
            x[historical], y[historical], groups[historical], x[test], metabolites=metabolites).items()]
        for method, setting, prediction in bank:
            group_errors = grouped_losses(groups[test], profile_distance(prediction, y[test], metabolites))[1]
            loss.setdefault((method, setting), []).extend(group_errors.mean(axis=1))
    means = {key: float(np.mean(value)) for key, value in loss.items()}
    choices = {method: min(((v, s) for (m, s), v in means.items() if m == method))[1]
               for method, _ in means}
    forecasts = {m: v for m, s, v in reference_forecasts(x, y, q, metabolites) if s == choices[m]}
    forecasts.update(shared_forecasts(x, y, groups, q, folder, tracer, metabolites))
    chosen = min(CANDIDATES[:2], key=lambda k: means[k, "fixed"])
    forecasts["history_selected_shared"] = forecasts[chosen]
    choices["history_selected_shared"] = chosen
    return forecasts, choices


def read_panel(workbook, names, time, tracer, metabolites=METABOLITES):
    return np.hstack([read_mid(workbook, names, f"{compound}{tracer}{time}", s.stop - s.start)
                      for compound, s in metabolites.items()])


def prepare(source, folder, metabolites=METABOLITES, tracers=("G", "Q")):
    with np.load(source / "inputs.npz") as roster:
        names, groups, train = (roster[key] for key in ("targets", "patient", "pilot"))
    if set(groups[train]) & set(groups[~train]):
        raise ValueError("A donor appears on both sides of the frozen split")
    book = source / "NSCLC_tableS1.xlsx"
    for tracer in tracers:
        early = read_panel(book, names, 6, tracer, metabolites)
        # Accept late values only for historical cells before forecasts are saved.
        late_history = read_panel(book, names[train], 24, tracer, metabolites)
        complete = np.isfinite(early).all(axis=1)
        keep = complete[train] & np.isfinite(late_history).all(axis=1)
        np.savez_compressed(folder / f"{tracer}_inputs.npz",
                            x=early[train][keep], y=late_history[keep], groups=groups[train][keep],
                            historical_names=names[train][keep], q=early[~train & complete],
                            names=names[~train & complete], held_groups=groups[~train & complete])
    files = ("NSCLC_author.xlsx", "NSCLC_tableS1.xlsx", "inputs.npz")
    (folder / "sources.json").write_text(json.dumps({f: sha(source / f) for f in files}, indent=2) + "\n")


def freeze(folder, metabolites=METABOLITES, tracers=("G", "Q"), extension=None):
    receipt = {}
    for tracer in tracers:
        inputs = folder / f"{tracer}_inputs.npz"
        with np.load(inputs) as d:
            forecasts, choices = fit_and_predict(d["x"], d["y"], d["groups"], d["q"], folder, tracer, metabolites)
            if extension is not None:
                additional, settings = extension(d["x"], d["y"], d["groups"], d["q"], folder)
                forecasts.update(additional)
                choices.update(settings)
            names, groups = d["names"], d["held_groups"]
            train_rows, train_groups = len(d["x"]), len(set(d["groups"]))
        path = folder / f"{tracer}_predictions.npz"
        np.savez_compressed(path, names=names, groups=groups, **forecasts)
        receipt[tracer] = dict(input_sha256=sha(inputs), predictions_sha256=sha(path), settings=choices,
                               historical_rows=train_rows, historical_groups=train_groups,
                               query_rows=len(names), query_groups=len(set(groups)))
    (folder / "forecast_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def rank_diagnostic(prediction, truth):
    good = [i for i in range(truth.shape[1]) if np.ptp(truth[:, i]) > 1e-12]
    # A constant prediction gives no information about donor ordering.
    return float(np.mean([spearmanr(prediction[:, i], truth[:, i]).statistic
                          if np.ptp(prediction[:, i]) > 1e-12 else 0 for i in good]))


def paired_comparison(loss, name, competitors, draws):
    central = {k: v.mean() for k, v in loss.items()}
    gain = min(central[k] for k in competitors) - central[name]
    resampled = np.stack([loss[k][draws].mean(axis=1) for k in competitors])
    bootstrap = resampled.min(axis=0) - loss[name][draws].mean(axis=1)
    return dict(gain=float(gain), ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist())


def raw_repeats(book, names, tracer, metabolites=METABOLITES):
    import re
    from openpyxl import load_workbook
    normalize = lambda label: re.sub(r"[^A-Z0-9]", "", str(label).upper()).removeprefix("NCI")
    wb = load_workbook(book, read_only=True, data_only=True)
    by_metabolite = {}
    requested = {normalize(n) for n in names}
    for compound, block in metabolites.items():
        key = f"{compound}{tracer}24"
        rows = iter(wb[key].values)
        sections, header = next(rows), next(rows)
        col = next(i for i, v in enumerate(header) if str(v).strip().lower() == "cell line")
        start = sections.index("Replicates")
        starts = [i for i in range(start, len(header)) if header[i] == key + "m0"]
        width = block.stop - block.start
        expected = tuple(f"{key}m{j}" for j in range(width))
        if len(starts) < 2 or any(header[i:i+width] != expected for i in starts):
            raise ValueError(f"Unrecognized replicate layout in {key}")
        matched = {}
        for row in rows:
            if row[col] is None or normalize(row[col]) not in requested:
                continue
            label = normalize(row[col])
            if label in matched:
                raise ValueError(f"Duplicate raw cell identity in {key}: {label}")
            matched[label] = isotope_fractions([row[i:i+width] for i in starts])
        by_metabolite[compound] = [matched.get(normalize(n)) for n in names]
    wb.close()
    return by_metabolite


def replicate_scores(raw, names, groups, predictions, metabolites=METABOLITES):
    line_losses = {}
    counts = dict(cells=0, measurements=0)
    for i in range(len(names)):
        evaluable = []
        for compound, block in metabolites.items():
            fractions = raw[compound][i]
            if fractions is None:
                continue
            fractions = fractions[np.isfinite(fractions).all(axis=1)]
            if len(fractions) < 2:
                continue
            other = (fractions.sum(axis=0) - fractions) / (len(fractions) - 1)
            errors = {k: float(0.5 * abs(v[i, block] - fractions).sum(axis=1).mean())
                      for k, v in predictions.items()}
            errors["other_late_repeats"] = float(0.5 * abs(other - fractions).sum(axis=1).mean())
            evaluable.append((len(fractions), errors))
        if len(evaluable) == len(metabolites):
            counts["cells"] += 1
            counts["measurements"] += sum(r for r, _ in evaluable)
            for k in evaluable[0][1]:
                line_losses.setdefault(k, []).append((groups[i], np.mean([e[k] for _, e in evaluable])))
    scores = {}
    for k, pairs in line_losses.items():
        labels, errors = zip(*pairs)
        scores[k] = float(grouped_losses(np.asarray(labels), np.asarray(errors))[1].mean())
    counts["groups"] = len(set(label for label, _ in line_losses.get("other_late_repeats", [])))
    return dict(**counts, mean_total_variation=scores)


def score(source, folder, metabolites=METABOLITES, candidates=CANDIDATES):
    receipt = json.loads((folder / "forecast_receipt.json").read_text())
    for name, digest in json.loads((folder / "sources.json").read_text()).items():
        if sha(source / name) != digest:
            raise ValueError(f"Source changed: {name}")
    report = {}
    for tracer, rec in receipt.items():
        path = folder / f"{tracer}_predictions.npz"
        if sha(path) != rec["predictions_sha256"]:
            raise ValueError("Predictions changed after freezing")
        with np.load(path) as bank:
            all_truth = read_panel(source / "NSCLC_tableS1.xlsx", bank["names"], 24, tracer, metabolites)
            keep = np.isfinite(all_truth).all(axis=1)
            names, groups, truth = bank["names"][keep], bank["groups"][keep], all_truth[keep]
            predictions = {k: bank[k][keep] for k in bank.files if k not in ("names", "groups")}
        labels = np.unique(groups)
        rows = {k: grouped_losses(groups, profile_distance(v, truth, metabolites))[1] for k, v in predictions.items()}
        losses = {k: v.mean(axis=1) for k, v in rows.items()}
        rng = np.random.default_rng(20261206)
        draws = rng.integers(len(labels), size=(5000, len(labels)))
        competitors = sorted(set(rows) - set(candidates))
        comparisons = {k: paired_comparison(losses, k, competitors, draws) for k in candidates}
        matched = losses["shared_landmark"].mean()
        shuffled = []
        for _ in range(499):
            perm = rng.permutation(len(groups))
            while np.any(groups[perm] == groups):
                perm = rng.permutation(len(groups))
            diff = profile_distance(predictions["shared_landmark"][perm], truth, metabolites)
            shuffled.append(grouped_losses(groups, diff)[1].mean())
        raw = raw_repeats(source / "NSCLC_author.xlsx", names, tracer, metabolites)
        report[tracer] = dict(historical_rows=rec["historical_rows"], historical_groups=rec["historical_groups"],
            held_lines=len(names), held_groups=len(labels), selected=rec["settings"], comparison=comparisons,
            mean_total_variation={k: float(v.mean()) for k, v in losses.items()},
            per_metabolite={k: dict(zip(metabolites, v.mean(axis=0))) for k, v in rows.items()},
            within_fraction_spearman={k: rank_diagnostic(grouped_losses(groups, v)[1], grouped_losses(groups, truth)[1])
                                      for k, v in predictions.items()},
            shuffled_shared_mean=float(np.mean(shuffled)), shuffled_minus_matched=float(np.mean(shuffled)-matched),
            repeats=replicate_scores(raw, names, groups, predictions, metabolites))
        np.savez_compressed(folder / f"{tracer}_evaluation.npz", names=names, groups=groups, truth=truth, **predictions)
    (folder / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "freeze", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if args.stage == "freeze":
        freeze(args.folder)
    elif args.stage == "prepare":
        prepare(args.source, args.folder)
    else:
        score(args.source, args.folder)
