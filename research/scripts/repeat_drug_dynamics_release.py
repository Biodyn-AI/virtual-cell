"""Issue late forecasts with ordered hash seals and release measured endpoints only after all issues."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_drug_dynamics_data import FIELDS, boston, dusseldorf, file_sha, meyer
from repeat_drug_dynamics_development import labels


def verify(root, clock):
    manifest = json.loads((root / f"issue_{clock}_seal.json").read_text())
    for name, h in manifest["parts"].items():
        if file_sha(root / name) != h:
            raise ValueError(f"{clock}h seal mismatch: {name}")
    return manifest


def seal(root, clock):
    previous = {48: 24, 64: 48}.get(clock)
    if previous is not None:
        verify(root, previous)
    parts = [
        "frozen_plan.md",
        "raw_registry.json",
        "development/choice.json",
        f"development/history_{clock}.npz",
        f"prefix_{clock}.npz",
        f"found_inputs_{clock}.npz",
    ]
    nom = json.loads((root / "development/choice.json").read_text())["selected"]
    with np.load(root / f"prefix_{clock}.npz") as inp:
        ids = {k: inp[k] for k in FIELDS}
        n = len(ids["well"])
    predictions = {}
    for bank in ["rules", "published", "tabicl", "kumo_large", "tabdpt"]:
        name = f"{bank}_{clock}.npz"
        parts.append(name)
        with np.load(root / name) as f:
            if predictions.keys() & set(f.files):
                raise ValueError("Duplicated challenger")
            predictions.update({k: f[k] for k in f.files})
    values = np.stack(list(predictions.values()))
    if nom not in predictions or values.shape[1] != n or not np.isfinite(values).all():
        raise ValueError("Incomplete external forecast")
    name = f"forecasts_{clock}.npz"
    np.savez_compressed(root / name, values=values, names=list(predictions), **ids)
    parts.append(name)
    if previous:
        parts.append(f"issue_{previous}_seal.json")
    (root / f"issue_{clock}_seal.json").write_text(
        json.dumps(
            {
                "selected": nom,
                "methods": len(values),
                "rows": n,
                "parts": {k: file_sha(root / k) for k in parts},
            },
            indent=2,
        )
        + "\n"
    )


def verify_sources(root):
    expected = json.loads((root / "raw_registry.json").read_text())["sources"]
    for name, digest in expected.items():
        if file_sha(root / "source" / name) != digest:
            raise ValueError(f"Original source archive changed: {name}")


def release(root):
    manifests = {c: verify(root, c) for c in (24, 48, 64)}
    if (root / "frozen_chronos_plan.md").is_file():
        extension = json.loads((root / "chronos_primary_seal.json").read_text())
        from repeat_drug_dynamics_chronos import required_parts

        if (
            set(extension["parts"]) != set(required_parts())
            or extension["methods"] != 58
        ):
            raise ValueError("Incomplete time-series competitor seal")
        if any(file_sha(root / k) != v for k, v in extension["parts"].items()):
            raise ValueError("The time-series competitor freeze changed")
    verify_sources(root)
    for c in manifests:
        curves = boston(root / "source", c + 24)
        if c != 64:
            curves.update(dusseldorf(root / "source", c + 24))
            curves.update(meyer(root / "source", c + 24))
        with np.load(root / f"prefix_{c}.npz") as bank:
            target = labels(bank, curves)
            np.savez_compressed(
                root / f"truth_{c}.npz", actual=target, **{k: bank[k] for k in FIELDS}
            )
    (root / "joint_release.json").write_text(
        json.dumps(
            {
                "time_series_freeze": (
                    file_sha(root / "chronos_primary_seal.json")
                    if (root / "frozen_chronos_plan.md").is_file()
                    else None
                ),
                "issues": {
                    str(c): file_sha(root / f"issue_{c}_seal.json") for c in manifests
                },
                "truth": {str(c): file_sha(root / f"truth_{c}.npz") for c in manifests},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["seal", "release"])
    p.add_argument("--clock", type=int, default=48)
    o = p.parse_args()
    if o.stage == "seal":
        seal(o.root, o.clock)
    else:
        release(o.root)
