"""Condense aligned frozen forecast banks into per-unit loss curves for acquisition experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from vhcell.shared_reference_policy import loss_curve


def save(
    folder,
    label,
    y,
    units,
    candidate,
    baseline,
    methods,
    scale,
    unit_cost,
    unit_description,
    source_files,
):
    units = np.asarray(units).astype(str)
    usable = np.isfinite(y).any(axis=1)
    if not usable.any():
        raise ValueError("No valid outcomes " + label)
    y, units = y[usable], units[usable]
    unique, idx = np.unique(units, return_inverse=True)
    mask = np.isfinite(y)
    denom = mask.sum(1)
    present = np.bincount(idx, weights=denom, minlength=len(unique)).astype(int)
    names = []
    risks = []
    pair = {}
    for name, p in methods:
        if name in names:
            continue
        p = np.asarray(p)[usable]
        if p.shape != y.shape or np.any(~np.isfinite(p[mask])):
            raise ValueError("Invalid member " + name)
        loss = np.nansum(abs(p - y) / scale, axis=1) / denom
        risks.append(np.bincount(idx, weights=loss) / np.bincount(idx))
        names.append(name)
        if name in (candidate, baseline):
            pair[name] = p
    curve = loss_curve(pair[candidate], pair[baseline], y, units, scale)
    np.testing.assert_allclose(curve[:, 0], risks[names.index(baseline)], rtol=1e-6)
    np.testing.assert_allclose(curve[:, -1], risks[names.index(candidate)], rtol=1e-6)
    dst = folder / (label + ".npz")
    np.savez_compressed(
        dst,
        units=unique,
        curve=curve,
        bank=np.array(risks),
        methods=names,
        measurements=present,
    )
    return dict(
        candidate=candidate,
        baseline=baseline,
        known_unit=unit_description,
        eligible_units=len(unique),
        finite_observations=int(present.sum()),
        prior_receiving_references_per_arm=unit_cost,
        methods=len(names),
        sources=[str(v) for v in source_files],
        loss_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
    )


def extract(archives, folder):
    info = {}
    dd = archives / "2026-12-06-superiority-dependency"
    for k in ("prism", "gdsc2"):
        paths = [dd / f"{k}_forecasts.npz", dd / f"{k}_held.npz"]
        p, o = map(np.load, paths)
        for key in ("ids", "drugs"):
            np.testing.assert_array_equal(o[key], p[key])
        values = p["values"]
        info["genetic_" + k] = save(
            folder,
            "genetic_" + k,
            o["observed"],
            p["patients"],
            "coupled",
            "equal_blend",
            zip(p["names"], values),
            1.0,
            0,
            "DepMap patient family",
            paths,
        )
    pp = archives / "2026-12-06-superiority-protein"
    paths = [
        pp / "rppa" / name for name in ("forecasts.npz", "held.npz", "inputs.npz")
    ] + [pp / "mofa" / k for k in ("rppa.npz", "rppa_sensitivity.npz")]
    p, o, i, *extra = map(np.load, paths)
    for k in ("target", "project"):
        np.testing.assert_array_equal(o[k], i[k])
    sd = np.nanstd(i["y"], axis=0)
    for arm in ("A", "B"):
        take = i["panel"] == arm
        methods = (
            (k, bank[k][take])
            for bank in (p, *extra)
            for k in bank.files
            if k
            not in ("weight_names", "weight_values", "direct_names", "direct_values")
        )
        label = "protein_procan_" + arm
        info[label] = save(
            folder,
            label,
            o["y"][take],
            i["donor"][take],
            "transfer_stack",
            "augmented_direct_stack",
            methods,
            sd,
            0,
            "ProCan donor family",
            paths,
        )
    cc = archives / "2026-12-06-superiority-carbon"
    for k, ncomp in [("glucose", 3), ("glutamine", 3), ("amino", 2)]:
        path = cc / f"previous_{k}_evaluation.npz"
        z = np.load(path)
        # Native endpoint is half the sum of absolute ion errors, then mean across metabolites.
        y = z["truth"]
        scale = 2 * ncomp / y.shape[1]
        label = "carbon_" + k
        methods = ((n, z[n]) for n in z.files if n not in ("ids", "groups", "truth"))
        info[label] = save(
            folder,
            label,
            y,
            z["groups"],
            "carbon_pool_stack",
            "generic_stack",
            methods,
            scale,
            0,
            "lung cell-line family",
            [path],
        )
    tt = archives / "2026-12-06-superiority-time"
    for split in ("primary", "reserve"):
        paths = [tt / f"{split}_{k}.npz" for k in ("forecasts", "outcomes", "pilots")]
        p, o, i = map(np.load, paths)
        for k in ("names", "families"):
            np.testing.assert_array_equal(p[k], o[k])
            np.testing.assert_array_equal(p[k], i[k])
        vals = p["p"]
        yy = o["y"]
        complete = np.isfinite(yy).all(1)
        for arm, positive in (("normoxia", False), ("cobalt", True)):
            take = complete & ((i["x"][:, 6] >= 0) == positive)
            label = f"mcf7_{split}_{arm}"
            methods = ((str(k), v[take]) for k, v in zip(p["methods"], vals))
            info[label] = save(
                folder,
                label,
                yy[take],
                p["families"][take],
                "state_stack",
                "standard_stack",
                methods,
                1.0,
                0,
                "MCF7 ancestral lineage",
                paths,
            )
    for k in ("pack4c", "packs4d", "rpegeminin"):
        paths = [tt / f"{k}_{tag}.npz" for tag in ("predictions", "outcomes")]
        p, o = map(np.load, paths)
        for field in ("ids", "groups"):
            np.testing.assert_array_equal(p[field], o[field])
        vals = p["p"]
        yy = o["y"]
        for arm in np.unique(o["groups"]):
            take = np.isfinite(yy).all(1) & (o["groups"] == arm)
            label = arm.replace("/", "_")
            model = (
                "scaled_conditional_horizon"
                if k == "rpegeminin"
                else "conditional_horizon"
            )
            base = ("raw_" if k == "rpegeminin" else "") + "local_all_ridge_change"
            methods = ((str(n), v[take]) for n, v in zip(p["methods"], vals))
            info[label] = save(
                folder,
                label,
                yy[take],
                o["ids"][take],
                model,
                base,
                methods,
                1.0,
                12,
                "tracked cell, well unlabelled",
                paths,
            )
    for entry in info.values():
        entry["sources"] = [
            str(Path(f).relative_to(archives)) for f in entry["sources"]
        ]
    (folder / "cohorts.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    extract(a.archives, a.folder)
