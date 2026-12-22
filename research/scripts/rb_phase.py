"""Project the five native nuclear RB states into phosphosite and population measurements."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri


RB = ("pRB", "pRBp", "pRBpp", "pRBc1", "pRBc2")
CELL_CYCLE = ("E2F", "Md", "Mdp27", "Me", "Ma", "Mb", "p27")
MEDIUM = ("L", "E", "H", "HGF", "P", "F", "I", "INS")


def pools(row):
    unmodified, mono, hyper, bound, bound_mono = (np.asarray(row[k], dtype=float) for k in RB)
    total = unmodified + mono + hyper + bound + bound_mono
    if np.any(total <= 0):
        raise ValueError("Expected positive nuclear RB pool")
    s780 = hyper + (mono + bound_mono) / 14
    return {"total": total, "S780": s780, "S807_811": hyper, "S780_fraction": s780 / total,
            "S807_811_fraction": hyper / total, "S780_free_only": hyper + mono / 14,
            "phospho_any": hyper + mono + bound_mono,
            "old_fraction": hyper / (unmodified + mono + hyper)}


def percent(values, modeled_anchors, measured_anchors, link):
    x, anchors, endpoints = (np.asarray(v, dtype=float) for v in (values, modeled_anchors, measured_anchors))
    if (not np.isfinite(x).all() or not np.isfinite(anchors).all() or np.any(np.diff(anchors) == 0)
            or endpoints.shape != (2,) or np.any(endpoints <= 0) or np.any(endpoints >= 100)):
        raise ValueError("Expected distinct finite anchors and non-extreme percentages")
    if link == "lognormal":
        if np.any(x <= 0) or np.any(anchors <= 0):
            raise ValueError("Lognormal reporter requires a positive concentration")
        fraction = (np.log(x) - np.log(anchors[0])) / (np.log(anchors[1]) - np.log(anchors[0]))
        limits = ndtri(endpoints / 100)
        return 100 * ndtr(limits[0] + fraction * np.diff(limits)[0])
    affine = endpoints[0] + (x - anchors[0]) / np.diff(anchors)[0] * np.diff(endpoints)[0]
    if link == "affine":
        return affine
    if link == "clipped":
        return np.clip(affine, 0, 100)
    raise ValueError("Unknown percentage reporter")


def exchange(cell, state):
    fresh = np.array(state, copy=True)
    fresh[[cell.species.index(s) for s in MEDIUM]] = 0
    return fresh


def simulate(protocol, age, dose_list, arm, tol=1.e-9, duration=72, dt=.5, withdrawal=None):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation, FIT, HGF_MASS
    from score_flat90_transfer import read_json, sha
    from vhcell.preincubation import add_ligand_bolus

    cell, _, erk_weights, fingerprint = preparation(tol, 1)
    if protocol in ("fed", "gross", "withdrawn"):
        start = add_ligand_bolus(cell.species, cell.initial_state, "E", 3.12)
        start = add_ligand_bolus(cell.species, start, "INS", 10000 / 5.808)
        end = solve(cell, start, [0, age * 60], tol).y[:, -1]
        prepared = exchange(cell, end)
    elif protocol == "stock":
        prepared = cell.initial_state.copy()
    else:
        raise ValueError("Unknown preparation")
    stop = (18 if protocol == "gross" else 0) if withdrawal is None else withdrawal
    if stop > 0:
        prepared = exchange(cell, solve(cell, prepared, [0, stop * 60], tol).y[:, -1])
    if arm == "insulin":
        prepared = add_ligand_bolus(cell.species, prepared, "INS", 10000 / 5.808)
    elif arm == "IGF1":
        prepared = add_ligand_bolus(cell.species, prepared, "I", 100 / 7.649)
    elif arm not in ("none", "HGF"):
        raise ValueError("Unknown co-stimulus")
    hours = np.arange(0., duration + dt / 2, dt)
    species = RB + CELL_CYCLE + ("E", "I", "INS", "HGF")
    indices = [cell.species.index(s) for s in species]
    availability = read_json(FIT)["fraction"]
    curves = {}
    for dose in dose_list:
        ligand, concentration = ("HGF", dose * availability / HGF_MASS) if arm == "HGF" else ("E", dose * .156)
        s = add_ligand_bolus(cell.species, prepared, ligand, concentration)
        series = solve(cell, s, hours * 60, tol).y
        rows = dict(zip(species, series[indices].tolist()))
        rows["doubly_phosphorylated_ERK_nmol"] = (erk_weights @ series).tolist()
        curves[str(float(dose))] = rows
    return {"model_sha256": fingerprint, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "hgf_fit_sha256": sha(FIT), "hours": hours.tolist(), "rtol": tol,
            "prep": protocol, "prep_fed_hours": age if protocol != "stock" else 0, "withdrawal_hours": stop,
            "arm": arm, "dose_units": "ng/mL EGF, or HGF for arm HGF", "curves": curves}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=("fed", "gross", "withdrawn", "stock"))
    p.add_argument("age", type=float)
    p.add_argument("arm", choices=("none", "insulin", "IGF1", "HGF"))
    p.add_argument("output", type=Path)
    p.add_argument("--doses-ng", type=float, nargs="+", required=True)
    p.add_argument("--rtol", type=float, default=1.e-9)
    p.add_argument("--withdrawal-hours", type=float)
    args = p.parse_args()
    if (args.age <= 0 or min(args.doses_ng) < 0 or len(set(args.doses_ng)) != len(args.doses_ng)
            or (args.withdrawal_hours is not None and args.withdrawal_hours < 0)):
        p.error("Check preconditioning hours and doses")
    run = simulate(args.protocol, args.age, args.doses_ng, args.arm, args.rtol, withdrawal=args.withdrawal_hours)
    args.output.write_bytes(gzip.compress(json.dumps(run, sort_keys=True, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
