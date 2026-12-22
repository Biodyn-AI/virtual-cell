"""Evaluate a first 24-hour count-loss warning from positive live-count growth."""
import argparse
import csv
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from count_live_transfer import event_metrics, live_screens
from count_live_transfer_challenge import calibrated_logit
from death_benchmark_counts import aliases, checked
from lineage_clock import save


FILES = {
    "HTS001": ("HTS001.csv", "e6ff575664705d6021d98e1dad41751c87d86a425a3794f7e2a7e3b12468d617"),
    "HTS031": ("HTS003.csv", "2a5b5a9bed53175127cf042ae49015e590d914c703d62a9872edad5dc3f670c3"),
    "HTS007": ("hts007.zip", "c5fc905372ace120f932c607bd139275ac68fe35089aa32b74ea3b9c1ec0ab8a"),
}
CLOCKS = (32, 56)


def prefix(times, counts, cutoff):
    """Use only recorded observations at or before cutoff, including for interpolation."""
    end = np.searchsorted(times, cutoff, side="right")
    if not end:
        return None
    t, y = times[:end], counts[:end]
    origin = float(t[-1])
    if origin < cutoff - 8 or t[0] > origin - 16 or not np.all(np.isfinite(y)) or min(y) < 0:
        return None
    sampled = np.interp([origin - 16, origin - 8, origin], t, y)
    steps = np.diff(np.log2(1 + sampled))
    return dict(origin=origin, start=float(y[-1]), early=float(steps[0]), late=float(steps[1]),
                eligible=bool(y[-1] >= 20 and sampled[2] >= sampled[1] and
                              np.all(y > .7 * np.maximum.accumulate(y))))


def future_loss(times, counts, origin, start):
    end = origin + 24.
    right = np.searchsorted(times, end)
    if right >= len(times) or right == 0:
        return None
    if times[right] != end and times[right] - times[right - 1] > 10:
        return None
    value = np.interp(end, times, counts)
    return bool(value <= .7 * start) if np.isfinite(value) and value >= 0 else None


def peer_growth(times, counts, origin):
    # Align each peer to its own last real observation. Peers >8 h stale are unavailable.
    p = prefix(times, counts, origin)
    return p["late"] if p else None


def replica_growth(group, target_well, origin):
    """Median preceding 16 h growth in other wells, including already-falling peers."""
    observed = []
    for well,t,y in group:
        if well != target_well:
            p = prefix(t,y,origin)
            if p:
                observed.append(p["early"] + p["late"])
    return float(np.median(observed)) if observed else None


def dose_features(curves, dose, origin, controls):
    doses = sorted({d for d, _, _ in curves})
    rank = doses.index(dose) / max(1, len(doses) - 1)
    others = [d for d in doses if d != dose]
    # Prefer the next higher concentration; at the top dose use the next lower one.
    neighbor = next((d for d in others if d > dose), others[-1] if others else None)
    def median_growth(group):
        growth = [peer_growth(t, y, origin) for _, t, y in group]
        observed = [g for g in growth if g is not None]
        return float(np.median(observed)) if observed else None
    return rank, median_growth([c for c in curves if c[0] == neighbor]), median_growth(controls)


def budget_metrics(p, truth):
    p, y = np.asarray(p, float), np.asarray(truth, bool)
    m = event_metrics(p, y)
    budget = .1 * len(p)
    boundary = np.sort(p)[-int(np.ceil(budget))]
    above, tied = p > boundary, p == boundary
    caught = np.sum(y[above]) + (budget - np.sum(above)) * np.mean(y[tied])
    return dict(m, precision10=float(caught / budget),
                recall10=float(caught / sum(y)) if any(y) else None)


def drug_keys(name):
    # Preserve named salt and brand aliases from the published Stanford workbook.
    equivalents = {"taxol": "paclitaxel", "5fu": "fluorouracil", "5fluorouracil": "fluorouracil",
                   "adriamycin": "doxorubicin", "azd9291": "osimertinib", "zd1839": "gefitinib",
                   "tarceva": "erlotinib", "lapatinibditosylate": "lapatinib"}
    return {equivalents.get(key, key) for key in aliases([name])}


def other_screens(rows, target, held_names=()):
    blocked = set().union(*(drug_keys(name) for name in
                            set(held_names) | {r["drug"] for r in rows if r["screen"] == target}))
    allowed = {name for name in {r["drug"] for r in rows} if not drug_keys(name) & blocked}
    return [r for r in rows if r["screen"] != target and r["drug"] in allowed]


def read_assay(raw, screen):
    path = checked(raw, FILES[screen])
    wells = defaultdict(list)
    with (ZipFile(path) if screen == "HTS007" else path.open()) as source:
        stream = TextIOWrapper(source.open("hts007.csv")) if screen == "HTS007" else source
        for r in csv.DictReader(stream):
            if r["drug1.units"] != "M" or not r["upid"].startswith(screen + "_"):
                raise ValueError(f"Unexpected plate or concentration units in {screen}")
            key = (r["upid"], r["cell.line"], r["drug1"], float(r["drug1.conc"]), r["well"])
            wells[key].append((float(r["time"]), float(r["cell.count"])))
    curves = {}
    for key, pairs in sorted(wells.items()):
        times, counts = np.array(sorted(pairs)).T
        if np.any(np.diff(times) <= 0) or (counts < 0).any() or not np.isfinite(counts).all():
            raise ValueError(f"Invalid well measurements {key}")
        curves[key] = (times, counts)
    return curves


def screen_rows(curves, screen, clocks=CLOCKS):
    panels, controls = defaultdict(list), defaultdict(list)
    for (plate, line, drug, dose, _), (t, y) in curves.items():
        if dose > 0:
            panels[plate, line, drug].append((dose, t, y))
        else:
            controls[plate, line].append((dose, t, y))
    rows, cache = [], {}
    for (plate, line, drug, dose, well), (t, y) in curves.items():
        if not dose:
            continue
        for clock in clocks:
            p = prefix(t, y, clock)
            if not p:
                continue
            event = future_loss(t, y, p["origin"], p["start"])
            if event is None:
                continue
            key = plate, line, drug, dose, p["origin"]
            if key not in cache:
                cache[key] = dose_features(panels[plate, line, drug], dose, p["origin"], controls[plate, line])
            rank, adjacent, vehicle = cache[key]
            rows.append(dict(p, screen=screen, plate=plate, line=line, drug=drug, dose=dose,
                             well=well, clock=clock, event=event, rank=rank, adjacent=adjacent, vehicle=vehicle))
    return rows


def stanford_training(raw):
    rows = []
    for line, (times, compounds, _) in live_screens(raw).items():
        for drug, y in sorted(compounds.items()):
            for clock in CLOCKS:
                p = prefix(times, y, clock)
                if p and p["eligible"]:
                    event = future_loss(times, y, p["origin"], p["start"])
                    if event is not None:
                        rows.append(dict(p, screen="Stanford", drug=drug, line=line, clock=clock, event=event))
    return rows


def features(rows, form):
    matrix = []
    for r in rows:
        growth = [r["early"], r["late"]]
        log_count = np.log2(1 + r["start"])
        values = {"count": [log_count], "dose_count": [r.get("rank"), log_count],
                  "peer_count": growth + [r.get("rank"), r.get("adjacent"), r.get("vehicle"), log_count],
                  "slope8": [growth[-1]], "slope16": [sum(growth)], "shape": growth,
                  "dose_rank": [r.get("rank")], "shape_dose": growth + [r.get("rank")],
                  "peer_model": growth + [r.get("rank"), r.get("adjacent"), r.get("vehicle")]}
        matrix.append(values[form])
    return np.asarray(matrix, float)


def fit(train, held, forms, predictions, label):
    y = np.array([r["event"] for r in train])
    if not len(y):
        raise ValueError(f"No eligible training records for {label}")
    for name in ("prevalence", *forms):
        if name == "prevalence" or np.unique(y).size == 1:
            probability = np.full(len(held), (y.sum() + .5) / (len(y) + 1))
        else:
            probability = calibrated_logit(features(train, name), y, features(held, name))
        for p, forecast in zip(probability, predictions):
            forecast[label + "_" + name] = float(p)


def completed_reference(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["eligible"]:
            groups[r["screen"], r["line"], r["drug"], r["clock"]][r["plate"], r["dose"]].append(r)
    for r in rows:
        if not r["eligible"]:
            continue
        by = groups[r["screen"], r["line"], r["drug"], r["clock"]]
        same = [v["event"] for v in by[r["plate"], r["dose"]] if v["well"] != r["well"]]
        other_doses = sorted((d, np.mean([v["event"] for v in wells])) for (p, d), wells in by.items()
                             if p == r["plate"] and d != r["dose"])
        other_plates = [v["event"] for (p, d), members in by.items() for v in members
                        if p != r["plate"] and d == r["dose"]]
        refs = {}
        if same:
            refs["completed_same_dose"] = float(np.mean(same))
        if other_doses:
            dose, prob = zip(*other_doses)
            refs["completed_other_dose"] = float(np.interp(np.log(r["dose"]), np.log(dose), prob))
        if other_plates:
            refs["completed_other_plate"] = float(np.mean(other_plates))
        r["references"] = refs


def report(rows):
    y = [r["event"] for r in rows]
    keys = sorted(set.intersection(*(set(r["prob"]) for r in rows)))
    metrics = {k: budget_metrics([r["prob"][k] for r in rows], y) for k in keys}
    refs = {}
    for name in ("completed_same_dose", "completed_other_dose", "completed_other_plate"):
        panel = [r for r in rows if name in r["references"]]
        if panel:
            truth = [r["event"] for r in panel]
            direct = {k: budget_metrics([r["prob"][k] for r in panel], truth) for k in keys}
            direct[name] = budget_metrics([r["references"][name] for r in panel], truth)
            refs[name] = dict(n=len(panel), events=sum(truth), metrics=direct)
    return dict(n=len(rows), events=sum(y), event_wells=len({(r["plate"], r["well"]) for r in rows if r["event"]}),
                wells=len({(r["plate"], r["well"]) for r in rows}), plates=len({r["plate"] for r in rows}),
                drugs=len({r["drug"] for r in rows}), metrics=metrics, references=refs)


def boot_intervals(rows, n=1000):
    """Paired Brier differences use drug, not individual well, as the resampling unit."""
    groups = sorted({r["drug"] for r in rows})
    keys = sorted(rows[0]["prob"])
    cells = np.zeros((len(groups), len(keys) + 1))
    for r in rows:
        ix = groups.index(r["drug"])
        cells[ix, 0] += 1
        cells[ix, 1:] += [(r["prob"][k] - r["event"])**2 for k in keys]
    rng = np.random.default_rng(8137)
    sums = cells[rng.integers(len(groups), size=(n, len(groups)))].sum(axis=1)
    means = sums[:, 1:] / sums[:, :1]
    chosen = keys.index("vanderbilt_peer_model")
    return {k: np.percentile(means[:, chosen] - means[:, j], [2.5, 97.5]).tolist()
            for j, k in enumerate(keys) if j != chosen}


def run(raw, output):
    banks = []
    compounds = {}
    for screen in FILES:
        curves = read_assay(raw, screen)
        compounds[screen] = sorted({drug for _, _, drug, dose, _ in curves if dose > 0})
        banks.extend(screen_rows(curves, screen))
    completed_reference(banks)
    source = stanford_training(raw)
    deployable = [r for r in banks if r["eligible"] and r["adjacent"] is not None and r["vehicle"] is not None]
    diagnostics, predictions = {}, []
    for screen in FILES:
        subset = [r for r in deployable if r["screen"] == screen]
        # Train from other screens after excluding every named chemical in the receiving experiment.
        stanford = other_screens(source, screen, compounds[screen])
        donor = other_screens(deployable, screen, compounds[screen])
        clocks = {}
        for clock in CLOCKS:
            target = [r for r in subset if r["clock"] == clock]
            if not target:
                continue
            tests = [{} for _ in target]
            s = [r for r in stanford if r["clock"] == clock]
            v = [r for r in donor if r["clock"] == clock]
            fit(s, target, ("slope8", "slope16", "shape", "count"), tests, "stanford")
            fit(v, target, ("slope8", "slope16", "shape", "dose_rank", "shape_dose", "peer_model",
                            "count", "dose_count", "peer_count"), tests, "vanderbilt")
            for r, forecast in zip(target, tests):
                r["prob"] = forecast
            clocks[clock] = dict(report(target), training=[(len(a), sum(r["event"] for r in a)) for a in (s,v)],
                                 brier_delta_ci=boot_intervals(target))
        first = {}
        for r in sorted(subset, key=lambda x: x["clock"]):
            first.setdefault((r["plate"],r["well"]), r)
        episodes = report(list(first.values()))
        diagnostics[screen] = dict(clocks=clocks, earliest_eligible=episodes,
                                   pooled=report(subset), first_brier_delta_ci=boot_intervals(list(first.values())),
                                   all_eligible=sum(r["screen"] == screen and r["eligible"] for r in banks))
        predictions.extend(subset)
    save(output, dict(version=1, raw=FILES, by_screen=diagnostics, predictions=predictions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.raw, args.output)
