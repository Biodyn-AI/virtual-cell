"""Issue fully keyed counts for every held photomicrograph before opening its physical reference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_models import bank

SITES = ("Seattle", "Bangkok", "Wageningen")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_forecasts(path, ids, nominee):
    with np.load(path, allow_pickle=False) as archive:
        fields = archive["ids"].tolist()
        names = archive["names"].tolist()
        values = archive["values"]
    if (
        ids != fields
        or len(set(fields)) != len(fields)
        or nominee not in names
        or len(set(names)) != len(names)
    ):
        raise ValueError("Issued forecast identities or nomination differ")
    if (
        values.shape != (len(names), len(ids))
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Invalid issued forecast values")
    return names


def protected_json(path, record):
    content = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Existing scientific receipt differs at {path}")
    path.write_text(content)


def selected_rows(stage, site, qualification=None):
    rows = [
        r
        for r in json.loads((stage / "source_roster.json").read_text())
        if r["site"] == site
    ]
    if qualification is None:
        return rows
    cut = json.loads(qualification.read_text())
    if site != "Wageningen" or cut["registry_sha256"] != digest(
        stage / "source_roster.json"
    ):
        raise ValueError("Qualified source and registry differ")
    eligible = set(cut["eligible"])
    selected = [r for r in rows if r["field"] in eligible]
    if eligible != {r["field"] for r in selected}:
        raise ValueError("Qualified source identity unknown")
    for role in ("calibration", "held"):
        if [r["field"] for r in selected if r["role"] == role] != cut[
            "eligible_" + role
        ]:
            raise ValueError("Qualified source role differs")
    return selected


def issue(stage, site, destination, nomination, native=None, qualification=None):
    rows = selected_rows(stage, site, qualification)
    result = destination / site
    result.mkdir(parents=True, exist_ok=True)
    observed = []
    cal = []
    held = []
    for r in rows:
        field = r["field"]
        meta = json.loads((stage / "observed" / site / (field + ".json")).read_text())
        features = json.loads(
            (stage / "features" / site / (field + ".json")).read_text()
        )
        if native is not None:
            record = json.loads((native / site / (field + ".json")).read_text())
            features.update(record["features"])
            if record["image_sha256"] != meta["pixel_sha256"]:
                raise ValueError(f"Native instance model image mismatch {site}/{field}")
        row = {
            "field": field,
            "group": r["group"],
            "role": r["role"],
            "pixel_sha256": meta["pixel_sha256"],
            "features": features,
        }
        if r["role"] == "calibration":
            if site == "Wageningen":
                measurement = json.loads(
                    (stage / "calibration_wageningen" / (field + ".json")).read_text()
                )
                count = measurement["count"]
            else:
                count = meta["calibration_count"]
            row["count"] = int(count)
            cal.append(row)
        else:
            held.append(row)
        observed.append(row)
    if len(cal) != (19 if qualification else 24):
        raise ValueError("Incorrect receiving reference budget")
    nominee = json.loads(nomination.read_text())["nominee"]
    ids = [r["field"] for r in held]
    forecasts = bank(
        [r["features"] for r in cal],
        [r["count"] for r in cal],
        [r["features"] for r in held],
        [r["group"] for r in cal],
    )
    names = list(forecasts)
    inputs = result / "inputs.json"
    protected_json(inputs, observed)
    file = result / "forecasts.npz"
    values = np.asarray([forecasts[n] for n in names])
    if file.exists():
        prior = verify_forecasts(file, ids, nominee)
        with np.load(file) as z:
            if prior != names or not np.array_equal(z["values"], values):
                raise ValueError("Competing immutable bank exists")
    else:
        np.savez_compressed(file, ids=ids, names=names, values=values)
    verify_forecasts(file, ids, nominee)
    protected_json(
        result / "receipt.json",
        {
            "site": site,
            "nominee": nominee,
            "forecast_sha256": digest(file),
            "inputs_sha256": digest(inputs),
            "nomination_sha256": digest(nomination),
            "registry_sha256": digest(stage / "source_roster.json"),
            "fields": len(held),
            "methods": len(names),
            "native": bool(native),
            "qualification_sha256": digest(qualification) if qualification else None,
        },
    )


def seal(stage, destination, nomination, qualification=None):
    nominee = json.loads(nomination.read_text())["nominee"]
    files = {}
    for site in ("Wageningen",) if qualification else SITES:
        roster = selected_rows(stage, site, qualification)
        folder = destination / site
        ids = [r["field"] for r in roster if r["site"] == site and r["role"] == "held"]
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt.get("qualification_sha256") != (
            digest(qualification) if qualification else None
        ):
            raise ValueError("Qualification receipt differs")
        for name, key in [
            ("forecasts.npz", "forecast_sha256"),
            ("inputs.json", "inputs_sha256"),
        ]:
            if digest(folder / name) != receipt[key]:
                raise ValueError("Forecast input or output changed")
        if receipt["registry_sha256"] != digest(
            stage / "source_roster.json"
        ) or receipt["nomination_sha256"] != digest(nomination):
            raise ValueError("Registration differs")
        verify_forecasts(folder / "forecasts.npz", ids, nominee)
        for name in ("forecasts.npz", "inputs.json", "receipt.json"):
            files[str((folder / name).relative_to(stage))] = digest(folder / name)
    protected_json(
        destination / "seal.json",
        {
            "nominee": nominee,
            "source_roster": digest(stage / "source_roster.json"),
            "nomination_sha256": digest(nomination),
            "files": files,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("nomination", type=Path)
    p.add_argument("action", choices=["seal", *SITES])
    p.add_argument("--native", type=Path)
    p.add_argument("--qualification", type=Path)
    a = p.parse_args()
    if a.action == "seal":
        seal(a.stage, a.destination, a.nomination, a.qualification)
    else:
        issue(a.stage, a.action, a.destination, a.nomination, a.native, a.qualification)
