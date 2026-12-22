"""Verify and score the separately issued New York external replication of F51."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_storage_scoring import draws, sign_test
from repeat_erythrocyte_storage_source import check_forecast, digest


def compare(truth, forecasts, names, candidate):
    idx = names.index(candidate)
    matches = np.max(np.abs(forecasts - forecasts[[idx]]), axis=(1, 2)) < 1e-10
    matches[idx] = False
    err = abs(forecasts - truth[None]).mean(axis=2).T
    mean = err.mean(axis=0)
    others = np.arange(len(names)) != idx
    positions = {
        "all": np.flatnonzero(others),
        "distinct": np.flatnonzero(others & ~matches),
    }
    distrib = {k: [] for k in positions}
    for counts in draws(len(truth)):
        av = counts @ err
        for k, pos in positions.items():
            distrib[k].append(av[:, pos].min(axis=1) - av[:, idx])
    res = {
        "rank": int(1 + np.sum(mean < mean[idx] - 1e-12)),
        "methods": len(names),
        "nominee_MAE": float(mean[idx]),
        "eligible_scored": len(truth),
        "aliases": np.array(names)[matches].tolist(),
        "ranking": sorted(zip(names, mean.tolist()), key=lambda z: z[1]),
    }
    for k, pos in positions.items():
        best = int(pos[np.argmin(mean[pos])])
        g = err[:, best] - err[:, idx]
        samples = np.concatenate(distrib[k])
        res[k] = {
            "strongest": names[best],
            "MAE": float(mean[best]),
            "gain": float(g.mean()),
            "two_sided_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "search_adjusted_lower": float(np.quantile(samples, 0.05 / (61 * 62))),
            "donor_gains": g.tolist(),
            "donor_wins": int((g > 1e-12).sum()),
            "exact_sign_p_vs_point_best": sign_test(g),
        }
    keys = {
        "without_coupling_blended",
        "without_partition_blended",
        "kinetic_chosen",
        "empirical_chosen",
    }
    for prefix in (
        "constant",
        "persistence",
        "native/",
        "SBML/",
        "Holzhuetter",
        "Mulquiney",
        "tabicl/",
        "tabdpt/",
        "boosted/",
        "kumo_small/",
        "kumo_medium/",
        "kumo_large/",
    ):
        pos = [i for i, n in enumerate(names) if n.startswith(prefix)]
        if pos:
            keys.add(names[min(pos, key=lambda j: mean[j])])
    res["named"] = {}
    for name in sorted(keys.intersection(names)):
        j = names.index(name)
        g = err[:, j] - err[:, idx]
        samples = np.concatenate([count @ g for count in draws(len(truth))])
        res["named"][name] = {
            "MAE": float(mean[j]),
            "gain": float(g.mean()),
            "paired_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return res


def score(source, model, auth):
    seal = model / "joint_seal.json"
    if digest(seal) != auth:
        raise ValueError("Different issued New York forecasts")
    issue = json.loads(seal.read_text())
    for name, h in issue["files"].items():
        if digest(model / name) != h:
            raise ValueError("Changed issued member " + name)
    released = json.loads((source / "held_receipt.json").read_text())
    if released["joint_sha256"] != auth or released["held_sha256"] != digest(
        source / "held.csv"
    ):
        raise ValueError("Different original assay release")
    donors = pd.read_csv(source / "early.csv").merge(
        pd.read_csv(source / "held.csv"),
        on=["id", "site", "unit"],
        how="left",
        validate="one_to_one",
    )
    with np.load(model / issue["forecast"], allow_pickle=False) as z:
        check_forecast(z, donors.id.tolist(), issue["nominee"])
        forecasts = z["values"]
        names = z["names"].tolist()
    obs = donors[["glucose3", "lactate3"]].to_numpy(float)
    out = {
        "family": 61,
        "extension_of": 51,
        "nominee": issue["nominee"],
        "joint_sha256": auth,
        "held_sha256": released["held_sha256"],
        "panels": {},
    }
    for label, mask in [
        ("NewYork", np.ones(len(donors), bool)),
        (
            "NewYork/without_first_layout_volunteer",
            donors.id.ne("NewYork/Vol9").to_numpy(),
        ),
    ]:
        panel = {}
        for measure, jj in [("joint", [0, 1]), ("glucose", [0]), ("lactate", [1])]:
            keep = np.flatnonzero(mask & np.isfinite(obs[:, jj]).all(axis=1))
            if not len(keep):
                raise ValueError("No valid measurements")
            panel[measure] = compare(
                obs[keep][:, jj], forecasts[:, keep][:, :, jj], names, issue["nominee"]
            )
            panel[measure]["ids"] = donors.id.iloc[keep].tolist()
            panel[measure]["missing"] = donors.id.loc[
                mask & ~np.isfinite(obs[:, jj]).all(axis=1)
            ].tolist()
        out["panels"][label] = panel
    out["hct_sensitivity"] = {}
    for term in ("50", "70"):
        for method, path in [
            ("classical", model / "sensitivity" / f"hct{term}_classical.npz"),
            ("native", model / "sensitivity" / f"hct{term}" / "parts/native.npz"),
        ]:
            with np.load(path, allow_pickle=False) as z:
                if z["ids"].tolist() != donors.id.tolist():
                    raise ValueError("Sensitivity unit order changed")
                ok = np.isfinite(obs).all(axis=1)
                v = z["values"][:, ok]
                err = abs(v - obs[ok]).mean(axis=(1, 2))
                nn = z["names"].tolist()
                primary = np.stack([forecasts[names.index(n), ok] for n in nn])
                delta = abs(v - primary).mean(axis=(1, 2))
                out["hct_sensitivity"][f"{term}/{method}"] = {
                    n: {"joint_MAE": float(x), "mean_change_in_forecast_mM": float(d)}
                    for n, x, d in zip(nn, err, delta, strict=True)
                }
    (model / "scores.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            k: (p["joint"]["rank"], p["joint"]["distinct"]["gain"])
            for k, p in out["panels"].items()
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("auth")
    score(**vars(cli.parse_args()))
