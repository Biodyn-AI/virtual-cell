"""Generate signed, disjoint training and held arrays from raw U2OS and NB4 movies."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def samples(points, start, end, event, track_start):
    """Frame units are hours. Keep input separate from the independent annotation."""
    rows = []
    for t in range(start + 2, end - 1):
        if not all(i in points for i in range(t - 2, t + 3)):
            continue
        x = np.r_[(t - track_start), points[t - 2], points[t - 1], points[t]]
        rows.append((t, x, float(t < event <= t + 2), points[t + 2]))
    return rows


def unc(path):
    with path.open() as file:
        rows = list(csv.reader(file))
    start = next(i for i, row in enumerate(rows) if row[0] == "Feature")
    cells = rows[start - 2]
    for j in range(1, len(cells), 4):
        who = cells[j]
        if not who:
            continue
        values = np.asarray(
            [[float(row[k]) for k in (0, j, j + 1, j + 3)] for row in rows[start + 1 :]]
        )
        valid = values[np.isfinite(values[:, 1:]).all(1)]
        if not len(valid):
            continue
        jumps = valid[valid[:, 3] == 2, 0]
        if not len(jumps):
            continue
        # The PCNA event has ten-minute precision. Retain the fraction of an hour.
        event = jumps[0] / 60
        points = {int(m / 60): np.array([r, g]) for m, r, g, _ in valid if m % 60 == 0}
        for t, x, y, future in samples(
            points, min(points), max(points), event, min(points)
        ):
            yield ("unc", who, who, t, x, y, future, int(who[4:]) <= 8)


def milan(source):
    wells = {"A1", "A2", "B3", "C4"}
    cycles = defaultdict(list)
    with (source / "nb4.csv").open() as file:
        for row in csv.DictReader(file):
            who, cycle = row["Track_Key"].split("_cycle:")
            if who.split("_")[0] in wells:
                cycles[who].append((int(cycle), int(row["FRAME"]), row["phase"]))
    for path in sorted((source / "raw").glob("*.csv")):
        well, field = path.name.split(".")[0], path.name.split(" - ")[1].split(".")[0]
        by_track = defaultdict(lambda: defaultdict(list))
        with path.open() as file:
            for row in csv.DictReader(file):
                who = f"{well}_{field}_{row['TRACK_ID']}"
                by_track[who][int(float(row["FRAME"]))].append(
                    [float(row["MEAN_INTENSITY_CH1"]), float(row["MEAN_INTENSITY_CH2"])]
                )
        for who, observations in by_track.items():
            annotated = defaultdict(dict)
            for cycle, t, phase in cycles.get(who, ()):
                annotated[cycle][t] = phase
            points = {
                t: np.asarray(v[0])
                for t, v in observations.items()
                if len(v) == 1 and np.isfinite(v[0]).all()
            }
            for cycle, flags in annotated.items():
                events = [t for t, s in flags.items() if s in ("G1/S", "S")]
                if not events or flags[min(flags)] != "G1":
                    continue
                for t, x, y, future in samples(
                    points, min(flags), max(flags), min(events), min(observations)
                ):
                    yield (
                        well,
                        well + "_" + field,
                        who,
                        t,
                        x,
                        y,
                        future,
                        int(field[1:]) <= 5,
                    )


def prepare(folder):
    source = folder / "source/reporter"
    groups = defaultdict(list)
    for cohort, field, who, t, x, y, future, cal in (
        *unc(source / "u2os.csv"),
        *milan(source),
    ):
        groups[cohort].append((field, who, t, x, y, future, cal))
    facts = {}
    for cohort, rows in groups.items():
        field, who, t, x, y, future, cal = map(np.asarray, zip(*rows))
        keys = np.array([f"{w}/{frame}" for w, frame in zip(who, t)])
        assert len(set(keys)) == len(keys)
        assert not set(field[cal]).intersection(field[~cal])
        shared = dict(x=x[~cal].astype("f4"), groups=field[~cal], keys=keys[~cal])
        np.savez_compressed(
            folder / f"reporter_{cohort}_inputs.npz",
            **shared,
            train_x=x[cal].astype("f4"),
            train_y=y[cal],
            train_future=future[cal].astype("f4"),
            train_group=field[cal],
        )
        np.savez_compressed(
            folder / f"reporter_{cohort}_outcomes.npz",
            keys=keys[~cal],
            event=y[~cal],
            future=future[~cal].astype("f4"),
        )
        facts[cohort] = dict(
            training_rows=int(cal.sum()),
            held_rows=int((~cal).sum()),
            training_groups=len(set(field[cal])),
            held_groups=len(set(field[~cal])),
            held_tracks=len(set(who[~cal])),
        )
    (folder / "reporter_cohorts.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(facts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    prepare(p.parse_args().folder)
