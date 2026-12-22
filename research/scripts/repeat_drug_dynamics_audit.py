"""Independently rejoin observed timestamps and physical count/area measurements after joint release."""

import argparse
import csv
import io
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from repeat_drug_dynamics_data import ALIASES, file_sha


def raw_tables(folder):
    hhu = {}
    boston = defaultdict(list)
    phase = {}
    with zipfile.ZipFile(folder / "hhu.zip") as archive:
        for name in archive.namelist():
            if "/input/data/" not in name or not name.endswith(".txt"):
                continue
            f = io.StringIO(archive.read(name).decode("utf-8-sig"))
            for line in f:
                if "Elapsed" in line:
                    break
            fields = line.strip().split("\t")
            line_name = Path(name).name.split("_")[0]
            for row in csv.DictReader(f, fieldnames=fields, delimiter="\t"):
                if not row["Elapsed"]:
                    continue
                for k, v in row.items():
                    if re.fullmatch(r"[A-P]\d+", k):
                        hhu[line_name, k, float(row["Elapsed"])] = float(v)
    for name in ("dose", "replicates"):
        tag = "repeat" if name == "replicates" else name
        with (folder / f"lahav_{name}.csv").open() as f:
            for row in csv.DictReader(f):
                for channel, c in [
                    ("objects", "tot_cells"),
                    ("live", "intersect_live_cells"),
                ]:
                    boston[
                        f"Boston {tag} {channel}", row["well"], float(row["Elapsed"])
                    ].append(float(row[c]))
    with tarfile.open(folder / "meyer.tgz") as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            n = Path(member.name).name
            if (
                "/data/singles/" not in member.name
                or not n.endswith("phase.csv")
                or n.startswith("030317-2")
            ):
                continue
            raw = archive.extractfile(member).read()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1252")
            lines = iter(csv.reader(text.splitlines()))
            header = next(r for r in lines if "Elapsed" in r)
            idx = header.index("Elapsed")
            records = list(lines)
            plate, line = n.split("_")[:2]
            for j, label in enumerate(header):
                match = re.fullmatch(
                    r"(.+?)\s+([-+.\deE]+)\s*(nM|uM|µM|μM)",
                    label.strip().replace("Â", ""),
                    re.I,
                )
                if not match:
                    continue
                d = match[1].lower().strip()
                drug = ALIASES.get(d, d)
                dose = float(match[2]) * (0.001 if match[3].lower() == "nm" else 1)
                key = (plate, line, drug, dose)
                if key in phase:
                    continue
                trace = defaultdict(list)
                for rec in records:
                    if len(rec) > j and rec[j].strip():
                        trace[float(rec[idx])].append(float(rec[j]))
                phase[key] = {t: np.mean(v) for t, v in trace.items()}
    return hhu, boston, phase


def check(root, field=50):
    if not (root / "joint_release.json").exists():
        raise ValueError("Joint holdout is not open")
    hhu, boston, phase = raw_tables(root / "source")
    score_name = (
        "external_scores.json" if field == 50 else f"expanded_scores_{field}.json"
    )
    score = json.loads((root / score_name).read_text())
    out = {}
    checks = json.loads((root / "joint_release.json").read_text())
    for c in (24, 48, 64) if field == 50 else (48,):
        if file_sha(root / f"truth_{c}.npz") != checks["truth"][str(c)]:
            raise ValueError("Truth hash differs")
        with (
            np.load(root / f"truth_{c}.npz") as z,
            np.load(
                root
                / (f"forecasts_{c}.npz" if field == 50 else "forecasts_48_expanded.npz")
            ) as f,
        ):
            metrics = {}
            site_z = z["site"]
            plate = z["plate"]
            w = z["well"]
            d = z["dose"]
            drug = z["drug"]
            line = z["line"]
            truth = z["actual"]
            for site in np.unique(site_z):
                m = (site_z == site) & (d > 0) & np.isfinite(truth)
                if not m.any():
                    continue
                delta = []
                nonexact = 0
                offset = 0.1 if site == "Meyer" else 1.0
                for j in np.flatnonzero(m):
                    if site == "Düsseldorf":
                        before = hhu[line[j], w[j], c]
                        after = hhu[line[j], w[j], c + 24]
                    elif site.startswith("Boston"):
                        before = sum(boston[site, w[j], c])
                        after = sum(boston[site, w[j], c + 24])
                    else:
                        trace = phase[plate[j], line[j], drug[j], d[j]]
                        if c not in trace or c + 24 not in trace:
                            nonexact += 1
                            continue
                        before = trace[c]
                        after = trace[c + 24]
                    delta.append(
                        abs(np.log2((after + offset) / (before + offset)) - truth[j])
                    )
                names = f["names"][:field].tolist()
                v = f["values"][:field, m]
                loss = np.abs(v - truth[m])
                units = np.char.add(np.char.add(plate[m], "/"), line[m])
                means = []
                for u in np.unique(units):
                    perdrug = []
                    for key in np.unique(drug[m][units == u]):
                        same = (units == u) & (drug[m] == key)
                        perdrug.append(
                            np.mean(
                                [
                                    loss[:, same & (d[m] == conc)].mean(1)
                                    for conc in np.unique(d[m][same])
                                ],
                                axis=0,
                            )
                        )
                    means.append(np.mean(perdrug, axis=0))
                scores = np.mean(means, axis=0)
                stored = score["results"][str(c)][site]["mae"]
                mae_delta = max(abs(stored[k] - scores[i]) for i, k in enumerate(names))
                if mae_delta > 1e-10 or (delta and max(delta) > 1e-8):
                    raise ValueError(
                        f"Independent raw count or MAE disagrees for {site} at {c} hours"
                    )
                metrics[site] = {
                    "independent_source_curves": len(delta),
                    "irregular_clock_omitted_from_exact_raw_check": nonexact,
                    "maximum_log_change_discrepancy": max(delta) if delta else None,
                    "all_method_mae_discrepancy": float(mae_delta),
                }
            out[c] = metrics
    audit_name = (
        "raw_and_scoring_verification.json"
        if field == 50
        else f"raw_and_scoring_verification_{field}.json"
    )
    (root / audit_name).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--field", choices=[50, 54, 58], type=int, default=50)
    args = p.parse_args()
    check(args.root, args.field)
