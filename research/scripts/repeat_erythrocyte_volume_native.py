"""Forecast refrigerated bag MCV with the released Rogers-Lew homeostasis simulator."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np


def native_rules(first, second, relative_week_one, relative_week_two):
    """Anchor or personalize the original simulated relative-volume trajectory."""
    first_gain = first * (relative_week_one - 1)
    next_gain = first * (relative_week_two - relative_week_one)
    amplitude = (
        np.clip((second - first) / first_gain, 0, 3) if abs(first_gain) > 1e-6 else 0
    )
    return {
        "direct": first * relative_week_two,
        "reanchored": second * relative_week_two / relative_week_one,
        "capacity_from_first_change": second + amplitude * next_gain,
        "half_capacity": second + 0.5 * (1 + amplitude) * next_gain,
    }


def simulate(runtime, mchc, hct, inhibition, days):
    process = subprocess.run(
        [
            "java",
            "-Xmx60m",
            "-Djava.awt.headless=true",
            "-cp",
            f"{runtime / 'rcm-1.0.2.jar'}:{runtime}",
            "StorageVolumeRCM",
            str(mchc),
            str(hct),
            str(inhibition),
            str(1440 * days),
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=100,
    )
    snapshots = [
        line.split("\t")
        for line in process.stdout.splitlines()
        if line.startswith("VOLUME\t")
    ]
    times = [float(row[2]) for row in snapshots]
    volumes = [float(row[3]) for row in snapshots]
    if (
        not np.allclose(times, [1440 * days, 2880 * days])
        or not np.isfinite(volumes).all()
        or min(volumes) <= 0
    ):
        raise ValueError(f"Native RCM produced an incomplete trajectory {snapshots}")
    return volumes


def main(early, runtime, output):
    with early.open() as stream:
        samples = list(csv.DictReader(stream))
    forecasts = {}
    audit = []
    for row in samples:
        first, second = float(row["mcv1"]), float(row["mcv2"])
        for inhibition in (0, 50, 100):
            relative = simulate(
                runtime,
                float(row["mchc1"]),
                float(row["hct1"]),
                inhibition,
                float(row["day2"]) - float(row["day1"]),
            )
            audit.append(
                {
                    "id": row["id"],
                    "NaK_pump_inhibition_pct": inhibition,
                    "relative_V_7d": relative[0],
                    "relative_V_14d": relative[1],
                }
            )
            for rule, value in native_rules(first, second, *relative).items():
                forecasts.setdefault(
                    f"Lew_RCM/4C/pump_inhibition_{inhibition}/{rule}", []
                ).append(value)
    names = list(forecasts)
    values = np.asarray([forecasts[n] for n in names])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Invalid native volume bank")
    np.savez_compressed(
        output, ids=[r["id"] for r in samples], names=names, values=values
    )
    output.with_suffix(".json").write_text(
        json.dumps({"simulator": "Rogers-Lew RCM 1.0.2", "records": audit}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("early", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
