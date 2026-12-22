"""Use original SBML rate laws with a finite storage-medium compartment."""

import argparse
import hashlib
import itertools
import json
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

# Native species concentrations are mM for Holzhütter and M for Mulquiney.
MODELS = {
    "Holzhuetter": ("BIOMD0000000070_url.xml", "Glcout", "Lacex", 1.0, 240.0, 48.0),
    "Mulquiney": ("MODEL5950552398_url.xml", "Glc", "Lace", 0.001, 86400.0, 172800.0),
}


def reservoir_xml(original, glucose, lactate):
    root = ET.fromstring(original)
    ns = root.tag.partition("}")[0] + "}"
    ET.register_namespace("", ns[1:-1])
    comps = root.find(".//{*}listOfCompartments")
    existing = comps.find("{*}compartment")
    medium = {
        k: v
        for k, v in existing.attrib.items()
        if k in ("size", "spatialDimensions", "constant", "units")
    }
    medium.update(id="storage_medium", size="1")
    ET.SubElement(comps, ns + "compartment", medium)
    for name in (glucose, lactate):
        node = next(
            s
            for s in root.findall(".//{*}listOfSpecies/{*}species")
            if s.get("id") == name
        )
        if node.get("boundaryCondition") != "true":
            raise ValueError("Native external substrate was not clamped")
        node.set("boundaryCondition", "false")
        node.set("constant", "false")
        node.set("compartment", "storage_medium")
    return ET.tostring(root, encoding="unicode")


def match_clock(times, points, observation, fit_to):
    """Minimize L1 distance over piecewise-linear native trajectories, keeping earliest ties."""
    use = {"joint": [0, 1], "glucose": [0], "lactate": [1]}[fit_to]
    selected = np.asarray(points)[:, use]
    ref = np.asarray(observation)[use]
    candidates = [(float(abs(selected[0] - ref).sum()), float(times[0]))]
    for i, (before, after) in enumerate(itertools.pairwise(selected)):
        d = after - before
        crossings = (ref[d != 0] - before[d != 0]) / d[d != 0]
        for fraction in (0.0, 1.0, *np.clip(crossings, 0.0, 1.0)):
            loss = float(np.abs(before + fraction * d - ref).sum())
            candidates.append(
                (loss, float(times[i] + fraction * (times[i + 1] - times[i])))
            )
    return min(candidates)[1]


def reset_origin(model, ids, cell, source, concentrations, hematocrit):
    model.resetAll()
    model["storage_medium"] = (1 - hematocrit) / hematocrit
    for name, value in zip(ids, cell):
        model[f"[{name}]"] = value
    for name, value in zip(source, concentrations):
        model[f"[{name}]"] = value


def advance(model, stop):
    current = model.model.getTime()
    if stop > current:
        model.simulate(current, stop, 2)


def generate(root, early):
    import roadrunner

    bank = {}
    stats = {}
    for title, (filename, g, l, units, warm, limit) in MODELS.items():
        native = (root / "literature" / filename).read_bytes()
        original = roadrunner.RoadRunner(native.decode())
        changed = reservoir_xml(native, g, l)
        model = roadrunner.RoadRunner(changed)
        original.integrator.maximum_num_steps = 60000
        model.integrator.maximum_num_steps = 60000
        ids = original.model.getFloatingSpeciesIds()
        stats[title] = {
            "original_sha256": hashlib.sha256(native).hexdigest(),
            "modified_sbml_sha256": hashlib.sha256(changed.encode()).hexdigest(),
            "receipts": [],
        }
        (root / "literature" / f"{title}_finite_medium.xml").write_text(changed)
        for row in early.itertuples(index=False):
            decision = np.array([row.glucose2, row.lactate2])
            origin = np.array([row.glucose1, row.lactate1])
            hratio = row.requested_day - row.day2
            hratio /= row.day2 - row.day1
            original.resetAll()
            original[f"[{g}]"] = origin[0] * units
            original[f"[{l}]"] = origin[1] * units
            resting = np.array([original[f"[{v}]"] for v in ids])
            initial_states = {"native_initial": resting}
            try:
                advance(original, warm)
                conditioned = np.array([original[f"[{v}]"] for v in ids])
                if not np.isfinite(conditioned).all():
                    raise ValueError("Nonfinite internal state")
                initial_states["first_draw_acclimated"] = conditioned
            except (RuntimeError, ValueError) as err:
                initial_states["first_draw_acclimated"] = None
                stats[title]["receipts"].append(
                    {"id": row.id, "event": "warmup_failed", "error": str(err)[:160]}
                )
            for gauge, cell in initial_states.items():
                times = [0.0]
                points = [origin.copy()]
                if cell is not None:
                    reset_origin(model, ids, cell, (g, l), origin * units, row.hct1)
                    for t in np.geomspace(limit * 1e-6, limit, 66):
                        try:
                            advance(model, t)
                            z = np.array([model[f"[{g}]"], model[f"[{l}]"]]) / units
                            if not np.isfinite(z).all() or np.any(z < 0):
                                break
                            times.append(float(t))
                            points.append(z)
                        except RuntimeError:
                            break
                for target in ("joint", "glucose", "lactate"):
                    label = f"native/{title}/{gauge}/fit_{target}"
                    tau = match_clock(times, np.stack(points), decision, target)
                    pred = decision.copy()
                    status = "finite_medium"
                    if cell is None or len(times) < 2:
                        status = "simulation_unavailable_persistence"
                    elif tau == 0.0:
                        status = "prefix_selected_zero_elapsed"
                    else:
                        try:
                            reset_origin(
                                model, ids, cell, (g, l), origin * units, row.hct1
                            )
                            advance(model, tau)
                            model["storage_medium"] = (1 - row.hct2) / row.hct2
                            model[f"[{g}]"] = decision[0] * units
                            model[f"[{l}]"] = decision[1] * units
                            advance(model, tau * (1 + hratio))
                            pred = np.array([model[f"[{g}]"], model[f"[{l}]"]]) / units
                            if not np.isfinite(pred).all() or np.any(pred < 0):
                                raise ValueError("Nonphysical projected concentration")
                        except (RuntimeError, ValueError) as err:
                            pred = decision.copy()
                            status = "simulation_failed_persistence"
                            stats[title]["receipts"].append(
                                {
                                    "id": row.id,
                                    "event": "forecast_failed",
                                    "method": label,
                                    "error": str(err)[:150],
                                }
                            )
                    bank.setdefault(label, []).append(pred)
                    stats[title]["receipts"].append(
                        {
                            "id": row.id,
                            "method": label,
                            "clock": tau,
                            "prefix_grid_endpoint": times[-1],
                            "status": status,
                        }
                    )
    return bank, stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("early", type=Path)
    args = cli.parse_args()
    rows = pd.read_csv(args.early)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        bank, stats = generate(args.folder, rows)
    names = sorted(bank)
    np.savez_compressed(
        args.folder / "parts/native.npz",
        ids=rows.id.to_numpy(str),
        names=np.asarray(names),
        targets=np.array(["glucose", "lactate"]),
        values=np.array([bank[n] for n in names]),
    )
    (args.folder / "literature/native_receipt.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )
