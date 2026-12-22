"""Rebuild the Harvard growth benchmark from the technical workbooks and check every published output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(raw, registered, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory for replay")
    output.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    def run(name, *args):
        subprocess.run([sys.executable, "-B", str(scripts / f"hms_vehicle_growth_{name}.py"),
                        *map(str, args)], check=True, stdout=subprocess.DEVNULL)
    def artifact(name):
        return output / f"hms_vehicle_growth_{name}.json.gz"

    day_one = artifact("prefix")
    day_two = artifact("prefix48")
    run("data", "prefix24", raw, day_one)
    main = artifact("frozen")
    # This is the original lock for the unconstrained clock, mixed population,
    # Clemson field transport and the receiving-only empirical methods.
    subprocess.run([sys.executable, "-B", str(scripts / "hms_vehicle_growth.py"),
                    str(day_one), str(registered), str(main)], check=True, stdout=subprocess.DEVNULL)
    for hour in (48, 72):
        prefix = day_one if hour == 48 else day_two
        if hour == 72:
            run("data", "prefix48", raw, prefix)
        density = artifact(f"density_frozen{hour}")
        extra = [] if hour == 48 else ["--day-one", day_one]
        run("density_benchmark", prefix, hour, density, *extra)
        measured = artifact(f"observed{hour}")
        run("data", f"outcomes{hour}", raw, measured, "--prefix", prefix)
        run("density_score", density, measured, artifact(f"density_scores{hour}"))
        forecasts = [main, density] if hour == 48 else [density]
        locks = [f"{fingerprint(path)}={path}" for path in forecasts]
        run("score", prefix, measured, artifact(f"score{hour}"), *locks)

    expected = {p.name: fingerprint(p) for p in registered.glob("hms_vehicle_growth_*.json.gz")}
    rebuilt = {p.name: fingerprint(p) for p in output.glob("*.json.gz")}
    if expected != rebuilt:
        different = sorted(k for k in expected.keys() | rebuilt.keys() if expected.get(k) != rebuilt.get(k))
        raise ValueError(f"Replayed files differ from registered outputs: {different}")
    return rebuilt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("registered", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.raw, args.registered, args.output), indent=2, sort_keys=True))
