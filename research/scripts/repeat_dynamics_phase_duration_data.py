"""Build comparable post-G1 timing landmarks from the author-curated cell histories."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np


def peer_clock(records, who, issue):
    past = sorted(
        (
            (end, duration)
            for lineage, end, duration in records
            if lineage != who and end < issue
        ),
        reverse=True,
    )[:8]
    if not past:
        return np.nan, 0
    return float(np.exp(np.mean([np.log(d) for _, d in past]))), len(past)


def nb4(source):
    raw = defaultdict(dict)
    with (source / "reporter/nb4_curated_tracks.txt").open() as f:
        next(f)
        for row in f:
            # Conditions contain spaces. Phase is always the last field.
            a = row.split()
            raw[a[0]][int(a[1])] = a[-1]
    complete = defaultdict(dict)
    wells = {"A3", "A4", "B1", "B2", "B4", "C1", "C2", "C3"}
    with (source / "reporter/nb4.csv").open() as f:
        for r in csv.DictReader(f):
            who, ordinal = r["Track_Key"].split("_cycle:")
            if who.split("_")[0] in wells:
                complete[who, int(ordinal)][int(r["FRAME"])] = r["phase"]
    for (who, ordinal), flags in complete.items():
        w, field, track = who.split("_")
        start = min(flags)
        end = max(flags) + 1
        if ordinal == 1 and all(
            raw[who].get(t, "G1") == "G1" for t in (start - 1, start - 2)
        ):
            continue
        transitions = [t for t, phase in flags.items() if phase in ("G1/S", "S")]
        if not transitions:
            continue
        entry = min(transitions)
        if entry <= start or end <= entry:
            continue
        yield (
            "nb4_" + w,
            w,
            w + "_" + field,
            who,
            who + "/" + str(ordinal),
            float(start),
            float(entry),
            float(end),
            int(field[1:]) <= 5,
        )


def au(source):
    root = source / "au565"
    sys.path.insert(0, str(root))
    from lineage.LineageInputOutput import import_exp_data

    mapping = {"AU00602_B6": "tax2", "AU00602_C5": "tax3", "AU00602_D3": "palbo250"}
    for plate in ("AU00702", "AU00802"):
        for well, condition in [("B4", "tax2"), ("C3", "tax3"), ("D1", "palbo250")]:
            mapping[plate + "_" + well] = condition
    for path in sorted((root / "lineage/data/LineageData").glob("*.xlsx")):
        parts = path.stem.split("_")
        condition = mapping.get("_".join(parts[:2]))
        if condition is None:
            continue
        field = "_".join(parts[:3])
        plate = parts[0]
        for j, cells in enumerate(import_exp_data(path)):
            lineage = field + "/tree" + str(j)
            ends = {}
            for i, c in sorted(enumerate(cells), key=lambda item: item[1].gen):
                obs = np.asarray(c.obs, dtype=float)
                start = 0.0 if c.parent is None else ends[id(c.parent)]
                end = start + np.nansum(obs[2:4])
                ends[id(c)] = end
                if (
                    c.parent is None
                    or not np.all(obs[[0, 1, 4, 5]] == 1)
                    or not np.all(obs[2:4] > 0)
                ):
                    continue
                yield (
                    "au_" + condition,
                    plate,
                    field,
                    lineage,
                    lineage + "/" + str(i),
                    start,
                    start + obs[2],
                    end,
                    plate == "AU00602",
                )


def prepare(folder):
    source = folder / "source"
    byfield = defaultdict(list)
    for row in (*nb4(source), *au(source)):
        byfield[row[2]].append(row)
    cohorts = defaultdict(list)
    for field, cells in byfield.items():
        past = [(row[3], row[7], row[7] - row[6]) for row in cells]
        for cohort, rep, field, lineage, who, start, entry, end, cal in cells:
            for age in range(0, 25, 4):
                t = entry + age
                if t >= end:
                    break
                clock, n = peer_clock(past, lineage, t)
                x = [age, entry - start, clock, n]
                cohorts[cohort].append(
                    (rep, field, lineage, who + "@" + str(age), x, end - t, cal)
                )
    facts = {}
    for cohort, rows in cohorts.items():
        rep, field, g, keys, x, y, cal = map(np.asarray, zip(*rows))
        if not (cal.any() and (~cal).any()):
            raise ValueError((cohort, "unscorable"))
        assert len(set(keys)) == len(keys) and not set(field[cal]).intersection(
            field[~cal]
        )
        np.savez_compressed(
            folder / f"interval_{cohort}_inputs.npz",
            keys=keys[~cal],
            x=x[~cal],
            rep=rep[~cal],
            field=field[~cal],
            groups=g[~cal],
            train_x=x[cal],
            train_y=y[cal],
            train_field=field[cal],
        )
        np.savez_compressed(
            folder / f"interval_{cohort}_outcomes.npz", keys=keys[~cal], y=y[~cal]
        )
        facts[cohort] = dict(
            cal_rows=int(cal.sum()),
            cal_fields=len(set(field[cal])),
            held_rows=int((~cal).sum()),
            held_fields=len(set(field[~cal])),
            held_lineages=len(set(g[~cal])),
            held_cells=len(set(k.split("@")[0] for k in keys[~cal])),
            held_rows_seen_peers=int((x[~cal, 3] > 0).sum()),
        )
    (folder / "interval_cohorts.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(facts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    prepare(p.parse_args().folder)
