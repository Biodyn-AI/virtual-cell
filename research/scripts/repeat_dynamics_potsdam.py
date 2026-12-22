"""Replay two prespecified predictors on the separate Potsdam FUCCItrack release."""

import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from repeat_dynamics_reporter_data import samples
from repeat_dynamics_reporter_model import run, transform
from repeat_dynamics_phase_duration import fit
from repeat_dynamics_phase_duration_data import peer_clock
from repeat_dynamics_study import sha
from repeat_dynamics_verify import report


def founder(who, parents):
    seen = set()
    while parents[who] > 0:
        if who in seen:
            raise ValueError("Circular cell ancestry")
        seen.add(who)
        who = parents[who]
    return who


def partition(groups):
    unique = sorted(
        set(groups), key=lambda g: hashlib.sha256(f"potsdam-v1/{g}".encode()).digest()
    )
    return np.isin(groups, unique[: max(2, int(np.ceil(0.4 * len(unique))))])


def intensity(h, reporter, i):
    group = h[h["out/Cells/" + reporter][0, i]]
    if not isinstance(group, h5py.Group):
        return np.empty(0)
    vals = []
    for ref in group["MeanIntensity"][:].ravel():
        a = h[ref]
        values = a[()].ravel()
        vals.append(
            np.nan
            if a.attrs.get("MATLAB_empty", 0) or not len(values)
            else float(values[0])
        )
    return np.array(vals)


def prepare(folder):
    sessions = list((folder / "source/potsdam/official").rglob("*tmp_data.mat"))

    def n_cells(p):
        with h5py.File(p) as h:
            return h["out/Cells/times"].shape[1]

    src = max(sessions, key=n_cells)
    reporters = []
    durations = []
    with h5py.File(src) as h:
        annotated = h["durations/data"][:]
        parents = {int(i): int(p) for i, p in zip(annotated[0], annotated[1])}
        for j in range(len(parents)):
            who = int(annotated[0, j])
            root = founder(who, parents)
            onset, birth, division = annotated[[8, 12, 13], j]
            if not np.isfinite(onset):
                continue
            if (
                parents[who] > 0
                and np.isfinite([birth, division]).all()
                and birth < onset < division
            ):
                durations.append((root, who, birth, onset, division))
            red = intensity(h, "mCherry", j)
            green = intensity(h, "mVenus", j)
            n = min(len(red), len(green))
            times = h["out/times"][:n, j]
            # Raw region-property vectors use absolute movie frame indices and
            # retain empty pre-birth entries. The shorter cell-specific time
            # series begins at birth and cannot index these vectors.
            points = {
                int(round(t)): np.array([r, g])
                for t, r, g in zip(times, red, green)
                if np.isfinite([t, r, g]).all() and abs(t - round(t)) < 0.012
            }
            if not points:
                continue
            for age, x, y, future in samples(
                points, min(points), max(points), onset, min(points)
            ):
                reporters.append((root, f"{who}@{age}", x, [y, *future]))
    records = [(root, end, end - entry) for root, _, _, entry, end in durations]
    intervals = []
    for root, who, birth, entry, end in durations:
        for age in range(0, 25, 4):
            if entry + age >= end:
                break
            clock, n = peer_clock(records, root, entry + age)
            intervals.append(
                (
                    root,
                    f"{who}@{age}",
                    [age, entry - birth, clock, n],
                    end - entry - age,
                )
            )
    manifest = {
        "source_sha256": sha(src),
        "source_session": str(src.relative_to(folder)),
        "tasks": {},
    }
    for task, rows in [("reporter", reporters), ("interval", intervals)]:
        if not rows:
            manifest["tasks"][task] = {
                "scorable": False,
                "reason": "zero eligible trajectories",
            }
            continue
        groups, keys, x, y = map(np.asarray, zip(*rows))
        cal = partition(groups)
        cr, hr = np.unique(groups[cal]), np.unique(groups[~cal])
        facts = dict(
            cal_families=cr.tolist(),
            held_families=hr.tolist(),
            cal_rows=int(cal.sum()),
            held_rows=int((~cal).sum()),
            held_cells=len(set(k.split("@")[0] for k in keys[~cal])),
        )
        manifest["tasks"][task] = facts
        assert not set(cr).intersection(hr) and len(keys) == len(set(keys))
        facts["scorable"] = len(cr) >= 2 and len(hr) >= 2
        if facts["scorable"]:
            np.savez_compressed(
                folder / f"potsdam_{task}_inputs.npz",
                x=x[~cal],
                keys=keys[~cal],
                groups=groups[~cal],
                train_x=x[cal],
                train_y=y[cal],
                train_group=groups[cal],
            )
            np.savez_compressed(
                folder / f"potsdam_{task}_outcomes.npz", y=y[~cal], keys=keys[~cal]
            )
    (folder / "potsdam_cohorts.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


def freeze(folder):
    manifest = json.loads((folder / "potsdam_cohorts.json").read_text())
    seal = {}
    for task, counts in manifest["tasks"].items():
        if not counts["scorable"]:
            continue
        inputs = folder / f"potsdam_{task}_inputs.npz"
        dest = folder / f"potsdam_{task}_forecasts.npz"
        with np.load(inputs) as z:
            fields = {}
            if task == "reporter":
                bank, c, s = run(z["train_x"], z["train_y"], z["train_group"], z["x"])
                fields = dict(center=c, scale=s)
            else:
                bank = fit(z["train_x"], z["train_y"], z["train_group"], z["x"])
            assert all(np.isfinite(v).all() for v in bank.values())
            np.savez_compressed(
                dest,
                keys=z["keys"],
                methods=np.array(list(bank)),
                values=np.stack(list(bank.values())),
                **fields,
            )
        seal[task] = dict(inputs=sha(inputs), forecasts=sha(dest))
    (folder / "potsdam_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print("sealed", list(seal))


def score(folder):
    output = {}
    for task, receipt in json.loads((folder / "potsdam_seal.json").read_text()).items():
        get = lambda kind: folder / f"potsdam_{task}_{kind}.npz"
        assert (
            sha(get("inputs")) == receipt["inputs"]
            and sha(get("forecasts")) == receipt["forecasts"]
        )
        with (
            np.load(get("inputs")) as z,
            np.load(get("forecasts")) as f,
            np.load(get("outcomes")) as obs,
        ):
            assert np.array_equal(obs["keys"], z["keys"]) and np.array_equal(
                obs["keys"], f["keys"]
            )
            methods = f["methods"].tolist()
            g = z["groups"]
            p = f["values"]
            y = obs["y"]
            candidate = "candidate"
            if task == "reporter":
                delta = transform(y[:, 1:], f["center"], f["scale"]) - transform(
                    z["x"][:, -2:], f["center"], f["scale"]
                )
                losses = {
                    "phase_entry": (p[:, :, 0] - y[:, 0]) ** 2,
                    "reporter_delta": np.abs(p[:, :, 1:] - delta).mean(2),
                }
            else:
                losses = {
                    "remaining_hours": np.abs(p[:, :, 0] - y),
                    "four_hour_event": (p[:, :, 1] - (y <= 4)) ** 2,
                }
                candidate = "clock_full"
            for endpoint, loss in losses.items():
                units = np.stack([loss[:, g == gg].mean(1) for gg in np.unique(g)])
                sample = units[
                    np.random.default_rng(551).integers(
                        len(units), size=(4000, len(units))
                    )
                ].mean(axis=1)
                result = report(methods, candidate, units.mean(0), sample)
                result["losses"] = result.pop("brier")
                result.update(
                    held_families=len(units),
                    visits=len(y),
                    outcomes_sha256=sha(get("outcomes")),
                )
                output[endpoint] = result
                print(
                    endpoint,
                    result["losses"][candidate],
                    result["best"],
                    result["gain"],
                    result["reselect_ci"],
                )
    (folder / "potsdam_scores.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "freeze", "score"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    {"prepare": prepare, "freeze": freeze, "score": score}[a.stage](a.folder)
