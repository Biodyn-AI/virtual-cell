"""Forecast live object counts with paired live/dead microscopy from independent screens."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
from scipy.spatial import cKDTree

from lineage_clock import save

SOURCE = {
    "U2OS": (
        "U2OS^N + 1,833 compounds.xlsx",
        "f612c368ffa19af421fec9cce50f05d57e2188f187628f598a289809807b4a53",
    ),
    "T98G": (
        "T98G^N + DMSO + 1,833 compounds.xlsx",
        "9abe0cd2871d1d01a236f8df2f795f37615826b1a2daf482a19f8b29503f5d35",
    ),
    "T98G_TMZ": (
        "T98G^N + TMZ + 1,833 compounds.xlsx",
        "6c25a93e18dc6aaaeb14de3437fc3d50875d29a0827a2424deeff471777f21f1",
    ),
}
GRADE = (
    "NIHMS1607445-supplement-3.xlsx",
    "d97713dcfff09126f2e890467ab0b4e5c30e8365d3737d1af84f5712793d8250",
)
DIRECT = {
    "figure2c": (
        "41589_2024_1584_MOESM5_ESM.xlsx",
        "906a360310a6ad75096ec8cfb56716355097487bcd6372a6a5e084d208fad8d6",
    ),
    "extended5a": (
        "41589_2024_1584_MOESM15_ESM.xlsx",
        "cdc6559fc9bbf34e3623df4800b08dec02a5e4847bd18eb1c091f22f3e82b590",
    ),
}
HARVARD = (
    "Alpelisib",
    "Dasatinib",
    "Etoposide",
    "Neratinib",
    "Paclitaxel",
    "Palbociclib",
    "Trametinib",
    "Vorinostat",
)
LN2 = np.log(2.0)
HORIZON = 24.0


def checked(raw, pair):
    path = raw / pair[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != pair[1]:
        raise ValueError(f"Source checksum mismatch for {path.name}")
    return path


def normalize(name):
    return re.sub("[^a-z0-9]", "", name.lower())


def aliases(names):
    out = defaultdict(set)
    for name in names:
        for component in re.split(r"[()]", name):
            short = re.sub(
                r"\s+(?:HCl|hydrochloride|mesylate|tosylate|dihydrochloride|ditosylate|sodium|maleate|sulfate|phosphate)\b.*",
                "",
                component.strip(),
                flags=re.I,
            )
            if short:
                out[normalize(short)].add(name)
        out[normalize(name)].add(name)
    return out


def match_name(name, lookup):
    key = {"taxol": "paclitaxel"}.get(normalize(name), normalize(name))
    matches = lookup.get(key, [])
    return next(iter(matches)) if len(matches) == 1 else None


def fold(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:2], "little") % 10


def stack(raw):
    panels = {}
    for arm, spec in SOURCE.items():
        book = load_workbook(checked(raw, spec), read_only=True, data_only=True)
        rows = iter(book["Pass QC"].values)
        head = next(r for r in rows if r[0] in ("Compound", "Compound Name"))
        blocks = [i for i, x in enumerate(head) if x == "phenotypic_Marker"]
        if len(blocks) != 2 or blocks[0] != 1:
            raise ValueError("Changed original marker columns")
        n = blocks[1] - blocks[0] - 1
        ticks = np.array(head[2 : 2 + n])
        if not np.array_equal(ticks, head[blocks[1] + 1 : blocks[1] + 1 + n]) or not np.all(
            np.diff(ticks) > 0
        ):
            raise ValueError("Live/dead time grid mismatch")
        compounds = {}
        controls = []
        skipped = 0
        for r in rows:
            if r[1] != "SG+":
                continue
            if r[blocks[1]] != "mKate2+":
                raise ValueError("Unpaired live/dead record")
            name = str(r[0]).strip()

            def numeric(values):
                return np.array([float(v) if isinstance(v, (int, float)) else np.nan for v in values])

            live = numeric(r[blocks[1] + 1 : blocks[1] + 1 + n])
            dead = numeric(r[2 : 2 + n])
            if name in ("Control", "DMSO only", "TMZ only"):
                controls.append(live)
            elif name in compounds:
                raise ValueError(f"Repeated chemical {name}")
            elif np.isfinite(live[0]) and live[0] > 0:
                compounds[name] = (live, dead)
            else:
                skipped += 1
        book.close()
        panels[arm] = dict(time=ticks, controls=np.array(controls), records=compounds, skipped=skipped)
    return panels


def prefix(time, live, dead, origin):
    raw_live = np.array([live[np.flatnonzero(time == h)[0]] for h in range(origin - 24, origin + 1, 4)])
    raw_dead = np.array([dead[np.flatnonzero(time == h)[0]] for h in range(origin - 24, origin + 1, 4)])
    if min(raw_live) < 0 or min(raw_dead) < 0:
        raise ValueError("Counts must be nonnegative")
    # A disappearing dead object is not a negative death. Positive increments
    # are lower-resolution proxies and may include appearance or detection noise.
    dinc = np.maximum(0, np.diff(raw_dead))
    exposure = 4 * (raw_live[1:] + raw_live[:-1] + 2) / 2
    g = np.log((raw_live[-1] + 1) / (raw_live[0] + 1)) / 24
    old_g = np.log((raw_live[-3] + 1) / (raw_live[0] + 1)) / 16
    early_death = dinc[:-2].sum() / exposure[:-2].sum()
    recent_death = dinc[-2:].sum() / exposure[-2:].sum()
    total_death = dinc.sum() / exposure.sum()
    estimated_birth = max(0.0, old_g + early_death)
    llog = np.log2(raw_live + 1)
    slopes = (llog[-1] - llog[:-1]) / np.arange(24, 0, -4)
    live_features = [llog[-1], np.log2((raw_live[-1] + 1) / (live[0] + 1)), *slopes]
    dead_features = [np.log2(1 + raw_dead[-1] / (raw_live[-1] + 1)), early_death, recent_death, total_death]
    # Similar stress in cultures of different count density should give comparable
    # kinetics. Cap 24-hour rate extrapolation at +/-8 doublings for finite output.
    methods = {
        "constant": 0.0,
        "birth_only": estimated_birth * 24 / LN2,
        "physical_loss": (estimated_birth - recent_death) * 24 / LN2,
        "net24": g * 24 / LN2,
        "net8": slopes[-2] * 24,
        "net16": slopes[-4] * 24,
        "absolute8": np.log2(
            (max(0, raw_live[-1] + 3 * (raw_live[-1] - raw_live[-3])) + 1) / (raw_live[-1] + 1)
        ),
        "absolute16": np.log2(
            (max(0, raw_live[-1] + 1.5 * (raw_live[-1] - raw_live[-5])) + 1) / (raw_live[-1] + 1)
        ),
    }
    return dict(
        live=np.array(live_features), both=np.array([*live_features, *dead_features]), physical=methods
    )


def visits(panel, origin):
    time = panel["time"]
    i, j = [np.flatnonzero(time == z)[0] for z in (origin, origin + 24)]
    out = {}
    for name, (live, dead) in sorted(panel["records"].items()):
        # A zero current count may reflect tracking failure or total depletion;
        # retain it in the original panel and withhold division by zero at origin.
        prefix_index = (time >= origin - 24) & (time <= origin) & ((time - origin) % 4 == 0)
        history = np.r_[live[prefix_index], dead[prefix_index]]
        if (
            live[i] <= 0
            or not np.isfinite(live[j])
            or live[j] < 0
            or not np.isfinite(history).all()
            or np.min(history) < 0
        ):
            continue
        out[name] = dict(
            **prefix(time, live, dead, origin),
            start=live[i],
            initial=live[0],
            end=live[j],
            d0=dead[i],
            d1=dead[j],
            y=float(np.log2((live[j] + 1) / (live[i] + 1))),
        )
    return out


def predictions(target, donors):
    names = sorted(target)
    other = [(a, n, row) for a, g in donors.items() for n, row in sorted(g.items())]
    raw = {k: np.array([target[n]["physical"][k] for n in names]) for k in target[names[0]]["physical"]}
    train_ids = np.array([fold(n) for a, n, row in other])
    held_ids = np.array([fold(n) for n in names])
    y = np.array([r["y"] for a, n, r in other])
    for inputs in ("live", "both"):
        x = np.array([r[inputs] for a, n, r in other])
        xx = np.array([target[n][inputs] for n in names])
        for method in ("ridge", "neighbors"):
            raw[method + "_" + inputs] = np.zeros(len(names))
        for group in range(10):
            tr = train_ids != group
            test = held_ids == group
            if not test.any():
                continue
            # Feature centering, spread and all future donor counts are computed
            # after removing the held compound fold from every donor acquisition.
            center = x[tr].mean(0)
            spread = np.maximum(x[tr].std(0), 1e-6)
            z = np.clip((x[tr] - center) / spread, -5, 5)
            zt = np.clip((xx[test] - center) / spread, -5, 5)
            base = y[tr].mean()
            beta = np.linalg.solve(z.T @ z + 24 * np.eye(z.shape[1]), z.T @ (y[tr] - base))
            raw["ridge_" + inputs][test] = base + zt @ beta
            dist, index = cKDTree(z).query(zt, k=min(48, len(z)))
            weight = 1 / (0.1 + dist)
            raw["neighbors_" + inputs][test] = np.sum(weight * y[tr][index], axis=1) / weight.sum(1)
    raw["external_live"] = (raw["ridge_live"] + raw["neighbors_live"]) / 2
    raw["external_both"] = (raw["ridge_both"] + raw["neighbors_both"]) / 2
    raw["same_compound"] = np.array(
        [
            (
                np.mean([group[n]["y"] for group in donors.values() if n in group])
                if any(n in g for g in donors.values())
                else np.nan
            )
            for n in names
        ]
    )
    raw["matched_live"] = (raw["same_compound"] + raw["external_live"]) / 2
    raw["matched_both"] = (raw["same_compound"] + raw["external_both"]) / 2
    start = np.array([target[n]["start"] for n in names])
    p = {k: np.maximum(0.0, (start + 1) * np.exp2(np.clip(v, -8, 8)) - 1) for k, v in raw.items()}
    return names, p


def metrics(p, y, start):
    return dict(
        log2_mae=float(np.mean(abs(np.log2((p + 1) / (y + 1))))),
        count_mae=float(np.mean(abs(p - y))),
        declining_accuracy=float(np.mean((p < start) == (y < start))),
        predicted_change=float(np.mean(p - start)),
    )


def summarize(target, names, p):
    start = np.array([target[n]["start"] for n in names])
    y = np.array([target[n]["end"] for n in names])
    valid = np.isfinite(p["same_compound"])
    summaries = {}
    for key, mask in (
        ("all_named", np.ones(len(names), bool)),
        ("matched", valid),
        ("sharp", valid & (y <= 0.7 * start)),
    ):
        s = {}
        for method, pred in p.items():
            keep = mask & np.isfinite(pred)
            if keep.any():
                s[method] = dict(n=int(keep.sum()), **metrics(pred[keep], y[keep], start[keep]))
        summaries[key] = s
    severe = valid & (y <= 0.7 * start)
    rows = [target[n] for i, n in enumerate(names) if severe[i]]
    gains = {}
    for cand, base in (
        ("external_both", "external_live"),
        ("matched_both", "matched_live"),
        ("physical_loss", "net8"),
        ("matched_both", "same_compound"),
    ):
        error = np.abs(np.log2((p[base] + 1) / (y + 1))) - np.abs(np.log2((p[cand] + 1) / (y + 1)))
        for label, mask in (("all", valid), ("sharp", severe)):
            vals = error[mask]
            if len(vals):
                rng = np.random.default_rng(327)
                draws = np.array([rng.choice(vals, len(vals)).mean() for _ in range(1000)])
                gains[cand + "-" + base + "_" + label] = [
                    float(vals.mean()),
                    *np.quantile(draws, [0.025, 0.975]).tolist(),
                ]
    with_death = [r for r in rows if np.isfinite(r["d1"]) and r["d1"] >= 0]
    ratios = [(r["d1"] - r["d0"]) / (r["start"] - r["end"]) for r in with_death]
    return dict(
        metrics=summaries,
        gains=gains,
        sharp=dict(
            n=len(rows),
            dead_ascertained=len(with_death),
            net_dead_rise=int(sum(r["d1"] > r["d0"] for r in with_death)),
            median_dead_gain_per_net_loss=float(np.median(ratios)) if ratios else None,
        ),
    )


def grade_fold(gr, doubling):
    if gr < -1 or doubling <= 0:
        raise ValueError("Invalid growth rate or doubling time")
    return float((1 + gr) ** (72 / doubling))


def grade(raw, panels, allvis, allpred):
    book = load_workbook(checked(raw, GRADE), read_only=True, data_only=True)
    by_drug = defaultdict(list)
    for cell, drug, dt, dose, gr, *_ in list(book.worksheets[0].values)[1:]:
        if cell == "U2OS" and dose > 0:
            by_drug[drug].append((dose, grade_fold(gr, dt), dt))
    book.close()
    names, p = allpred
    idx = {n: i for i, n in enumerate(names)}
    lookup = aliases(names)
    time = panels["U2OS"]["time"]
    c = panels["U2OS"]["controls"]
    c0 = c[:, time == 0][:, 0]
    c72 = c[:, time == 72][:, 0]
    valid = np.isfinite(c0) & np.isfinite(c72) & (c0 > 0)
    control_log = float(np.median(np.log2((c72[valid] + 1) / (c0[valid] + 1))))
    rows = []
    for drug, series in sorted(by_drug.items()):
        name = match_name(drug, lookup)
        if name is None:
            continue
        series = sorted(series)
        dose, observed, dt = min(series, key=lambda item: (abs(np.log2(item[0] / 5)), item[0]))
        if not 2.5 <= dose <= 10:
            continue
        train = [(d, v) for d, v, _ in series if not np.isclose(d, dose)]
        lower = [(d, v) for d, v in train if d < dose]
        upper = [(d, v) for d, v in train if d > dose]
        if not lower or not upper:
            continue
        n = idx[name]
        r = allvis[name]

        def floorlog(value):
            return np.log2((value + 0.01) / 1.01)

        def standardized(end):
            logfold = np.log2((end + 1) / (r["initial"] + 1))
            return float(floorlog(np.exp2(np.clip(logfold / control_log * 72 / dt, -40, 15))))

        values = {k: standardized(a[n]) for k, a in p.items() if np.isfinite(a[n])}
        values["completed_stanford_u2os"] = standardized(r["end"])
        near = min(train, key=lambda v: abs(np.log(v[0] / dose)))
        values["umass_neighbor_dose"] = floorlog(near[1])
        d0, v0 = lower[-1]
        d1, v1 = upper[0]
        values["umass_interpolation"] = float(
            np.interp(np.log(dose), np.log([d0, d1]), [floorlog(v0), floorlog(v1)])
        )
        # Plotting-grid doses in the published table are not always exact
        # experimental levels; treat these as deposited dose-response estimates.
        ds, ys = zip(*[(d, floorlog(v)) for d, v, _ in series])
        bracket = float(np.interp(np.log(5), np.log(ds), ys)) if ds[0] <= 5 <= ds[-1] else None
        rows.append(
            dict(
                grade=drug,
                stanford=name,
                dose=dose,
                observed=floorlog(observed),
                doubling=dt,
                at_five=bracket,
                pred=values,
            )
        )
    shared = [r for r in rows if "same_compound" in r["pred"]]

    def errors(rows, bracket=False):
        endpoint = "at_five" if bracket else "observed"
        return (
            {
                k: float(np.mean([abs(r["pred"][k] - r[endpoint]) for r in rows]))
                for k in shared[0]["pred"]
                if not (bracket and k.startswith("umass_"))
            }
            if rows
            else {}
        )

    return dict(
        controls72_log2=control_log,
        n=len(shared),
        within1pct=sum(abs(r["dose"] / 5 - 1) <= 0.01 for r in shared),
        all=errors(shared),
        bracketed_at_five=errors([r for r in shared if r["at_five"] is not None], True),
        harvard=errors([r for r in shared if r["grade"] in HARVARD or r["grade"] == "Taxol"]),
        rows=shared,
    )


def external_count_predictions(time, live, dead, origin, endpoint, initial, start):
    """Transfer fixed Stanford rates to a direct UMass measurement at the origin."""
    horizon = endpoint - origin
    last = (origin // 4) * 4
    source = prefix(time, live, dead, last)["physical"]
    target_rate = np.log2(start / initial) / origin
    predictions = {
        "constant": start,
        "target_log_trend": start * 2 ** (target_rate * horizon),
        "target_absolute_trend": max(0.0, start + (start - initial) * horizon / origin),
    }
    for method in ("physical_loss", "birth_only", "net8", "net16", "net24"):
        rate = source[method] / 24
        predictions[method] = start * 2 ** np.clip(rate * horizon, -8, 8)
        predictions["blend_" + method] = start * 2 ** np.clip((rate + target_rate) * horizon / 2, -8, 8)
    # A privileged benchmark: both observations are in the finished donor assay.
    ratio = (np.interp(endpoint, time, live) + 1) / (np.interp(origin, time, live) + 1)
    predictions["complete_stanford"] = float(start * ratio)
    return predictions


def direct_counts(raw, panel):
    name = match_name("Etoposide", aliases(panel["records"]))
    live, dead = panel["records"][name]
    challenges = (("figure2c", "Fig. 2c", 45, 94, 2, 3, 1), ("extended5a", "ExData 5a", 24, 72, 12, 2, 24))
    outcomes = {}
    for study, sheet, origin, endpoint, first, count, unit in challenges:
        book = load_workbook(checked(raw, DIRECT[study]), read_only=True, data_only=True)
        rows = list(book[sheet].values)
        expected = "U2OS" if study == "figure2c" else "5000 nM"
        if rows[2 if study == "figure2c" else 3][first] != expected:
            raise ValueError(f"Cannot identify parental U2OS at 5 µM in {sheet}")
        series = {r[1] * unit: r[first : first + count] for r in rows if isinstance(r[1], (float, int))}
        book.close()
        replicates = []
        for i in range(count):
            initial = series[0][i]
            start = series[origin][i]
            end = series[endpoint][i]
            pred = external_count_predictions(panel["time"], live, dead, origin, endpoint, initial, start)
            replicates.append(dict(initial=initial, start=start, end=end, pred=pred))
        metrics = {
            k: float(np.mean([abs(np.log2((r["pred"][k] + 0.01) / (r["end"] + 0.01))) for r in replicates]))
            for k in replicates[0]["pred"]
        }
        outcomes[study] = dict(origin=origin, endpoint=endpoint, replicates=replicates, log2_mae=metrics)
    return outcomes


def run(raw):
    panels = stack(raw)
    out = {}
    cross = None
    for origin in (24, 48):
        visits_by_panel = {k: visits(v, origin) for k, v in panels.items()}
        by_panel = {}
        for name, targets in visits_by_panel.items():
            others = {k: v for k, v in visits_by_panel.items() if k != name}
            names, p = predictions(targets, others)
            per = summarize(targets, names, p)
            lookup = aliases(names)
            per["harvard"] = {}
            for drug in HARVARD:
                hit = match_name(drug, lookup)
                if hit:
                    i = names.index(hit)
                    r = targets[hit]
                    per["harvard"][drug] = dict(
                        start=r["start"],
                        end=r["end"],
                        dead0=r["d0"],
                        dead1=r["d1"],
                        predictions={k: float(a[i]) for k, a in p.items() if np.isfinite(a[i])},
                    )
            by_panel[name] = per
            if origin == 48 and name == "U2OS":
                cross = grade(raw, panels, targets, (names, p))
        out[str(origin)] = by_panel
    return dict(
        panels={
            k: dict(named=len(v["records"]), control_wells=len(v["controls"]), invalid=v["skipped"])
            for k, v in panels.items()
        },
        stanford=out,
        independent=cross,
        direct=direct_counts(raw, panels["U2OS"]),
        source_hashes={k: v[1] for k, v in {**SOURCE, "UMass": GRADE, **DIRECT}.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    save(args.output, run(args.raw))
