"""Score true later observations with acquisition- and drug-paired uncertainty."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_drug_dynamics_data import FIELDS, file_sha

ABLATION = {
    "coupled_rate_1": "uncoupled_rate_1",
    "coupled_rate_32": "uncoupled_rate_32",
    "project_coupled_half": "uncoupled_half",
    "project_capacity_half": "no_dose_capacity_half",
    "project_rate_tree_half": "project_without_dose",
}


def hierarchical(loss, units, drugs, doses):
    store = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, (u, c, d) in enumerate(zip(units, drugs, doses)):
        store[u][c][d].append(i)
    order = sorted(store)
    chem = sorted(set(drugs))
    matrix = np.full((len(order), len(chem), loss.shape[0]), np.nan)
    for ui, u in enumerate(order):
        for c, groups in store[u].items():
            matrix[ui, chem.index(c)] = np.mean(
                [loss[:, idx].mean(1) for idx in groups.values()], axis=0
            )
    return matrix, store


def summarize(names, pred, y, unit, drug, dose, nom, single, draws=5000):
    loss = np.abs(pred - y)
    matrix, store = hierarchical(loss, unit, drug, dose)
    mean = np.nanmean(np.nanmean(matrix, axis=1), axis=0)
    rng = np.random.default_rng(942917)
    alt = np.arange(len(names)) != nom
    site_draw = []
    if single:
        gains = np.zeros((draws, len(names)))
        # Retain all measured marker/seed conditions, concentrations and this sole drug.
        for cg in store.values():
            ds = next(iter(cg.values()))
            for idx in ds.values():
                # The full selection-adjusted run can take 100,000 draws over 58 predictors.
                for start in range(0, draws, 512):
                    stop = min(start + 512, draws)
                    samples = rng.choice(idx, (stop - start, len(idx)), replace=True)
                    gains[start:stop] += loss[:, samples].mean(2).T / (
                        len(store) * len(ds)
                    )
        site_draw = gains
    else:
        nu, nc, _ = matrix.shape
        matrix0 = np.nan_to_num(matrix)
        available = np.isfinite(matrix[:, :, 0])
        units = rng.multinomial(nu, np.ones(nu) / nu, draws)
        chem = rng.multinomial(nc, np.ones(nc) / nc, draws)
        for start in range(0, draws, 256):
            uw = units[start : start + 256]
            cw = chem[start : start + 256]
            denom = cw @ available.T
            vote = uw * (denom > 0)
            weighted = np.divide(
                uw, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0
            )
            sums = np.einsum("bu,bc,ucm->bm", weighted, cw, matrix0, optimize=True)
            valid = vote.sum(1) > 0
            site_draw.extend(sums[valid] / vote.sum(1)[valid, None])
    samples = np.asarray(site_draw)
    gains = samples - samples[:, nom, None]
    best = gains[:, alt].min(1)
    rival = np.flatnonzero(alt)[mean[alt].argmin()]
    single_rivals = {
        k: {
            "gain": float(mean[j] - mean[nom]),
            "CI97.5": np.quantile(gains[:, j], [0.0125, 0.9875]).tolist(),
        }
        for j, k in enumerate(names)
        if k.startswith("chronos")
        or k
        in [
            "persistence",
            "recent_12h",
            "recent_24h",
            "published_dip",
            "vuscope_all_observed_issue",
            "kumo_large_direct_median",
            "tabicl_direct_median",
            "tabdpt_direct_median",
            ABLATION.get(names[nom]),
        ]
    }
    return {
        "rows": len(y),
        "acquisition_line_blocks": len(set(unit)),
        "drugs": len(set(drug)),
        "rank": int(1 + (mean < mean[nom]).sum()),
        "mae": dict(zip(names, mean.tolist())),
        "best_competitor": names[rival],
        "gain_best": float(mean[rival] - mean[nom]),
        "CI97.5": np.quantile(best, [0.0125, 0.9875]).tolist(),
        "sequence_lower": float(np.quantile(best, 0.05 / (17 * 18))),
        "valid_draws": len(samples),
        "named": single_rivals,
        "fraction_of_measured_curves_declining": float(np.mean(y < 0)),
    }


def score(root, field=50):
    released = json.loads((root / "joint_release.json").read_text())
    nom = json.loads((root / "development/choice.json").read_text())["selected"]
    out = {}
    if field != 50:
        receipt = root / "chronos_primary_seal.json"
        if file_sha(receipt) != released["time_series_freeze"]:
            raise ValueError("Time-series seal changed after release")
        expanded = "forecasts_48_expanded.npz"
        if (
            file_sha(root / expanded)
            != json.loads(receipt.read_text())["parts"][expanded]
        ):
            raise ValueError("Expanded forecasts changed")
    for c in (24, 48, 64) if field == 50 else (48,):
        if file_sha(root / f"truth_{c}.npz") != released["truth"][str(c)]:
            raise ValueError("Truth no longer matches release")
        with (
            np.load(root / (f"forecasts_{c}.npz" if field == 50 else expanded)) as f,
            np.load(root / f"truth_{c}.npz") as y,
            np.load(root / f"prefix_{c}.npz") as z,
        ):
            if any(not np.array_equal(f[k], y[k]) for k in FIELDS):
                raise ValueError("Observation order disagrees")
            names = f["names"][:field].tolist()
            values = f["values"][:field]
            actual = y["actual"]
            out[c] = {}
            for site in np.unique(f["site"]):
                complete = (f["site"] == site) & (f["dose"] > 0)
                m = complete & np.isfinite(actual)
                if not m.any():
                    continue
                unit = np.array(
                    [str(p) + "/" + str(l) for p, l in zip(f["plate"], f["line"])]
                )
                comparison = (
                    names,
                    values[:, m],
                    actual[m],
                    unit[m],
                    f["drug"][m],
                    f["dose"][m],
                    names.index(nom),
                    site.startswith("Boston"),
                )
                result = summarize(*comparison)
                if result["sequence_lower"] > 0:
                    result = summarize(*comparison, draws=100000)
                result["issue_time_eligible"] = int(complete.sum())
                result["interval_scope"] = (
                    "wells within fixed cisplatin doses and seed/marker strata"
                    if site.startswith("Boston")
                    else "crossed acquisition/line and compound"
                )
                d = f["dose"]
                high = np.zeros(len(d), bool)
                for key in set(zip(unit[m], f["drug"][m])):
                    group = m & (unit == key[0]) & (f["drug"] == key[1])
                    high[group] = d[group] > np.median(np.unique(d[group]))
                growing = z["prefix"][:, -1] > z["prefix"][:, 4]
                result["subgroups"] = {}
                for name, sub in [
                    ("upper_doses", high),
                    ("lower_doses", ~high),
                    ("prefix_growing", growing),
                    ("prefix_not_growing", ~growing),
                ]:
                    k = m & sub
                    if k.any():
                        mat, _ = hierarchical(
                            np.abs(values[:, k] - actual[k]),
                            unit[k],
                            f["drug"][k],
                            d[k],
                        )
                        avg = np.nanmean(np.nanmean(mat, axis=1), axis=0)
                        j = names.index(nom)
                        result["subgroups"][name] = {
                            "rows": int(k.sum()),
                            "rank": int(1 + (avg < avg[j]).sum()),
                            "mae": float(avg[j]),
                            "gain": float(np.delete(avg, j).min() - avg[j]),
                        }
                out[c][site] = result
    (
        root
        / ("external_scores.json" if field == 50 else f"expanded_scores_{field}.json")
    ).write_text(
        json.dumps({"nominee": nom, "results": out}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--field", choices=[50, 54, 58], type=int, default=50)
    args = p.parse_args()
    score(args.root, args.field)
