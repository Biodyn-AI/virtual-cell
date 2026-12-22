"""Seal canonical numerical methods, preserving repeated algorithm names only once after exact checks."""

import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump_issue import write_forecasts

CLASSES = (
    "hand_direct",
    "hand_foundation",
    "native_direct",
    "native_foundation",
    "transfer",
    "published_current",
)


def collect_fields(banks):
    combined = {}
    for lane, methods in banks.items():
        for key, v in methods.items():
            name = key
            if lane == "native_direct":
                if key.startswith("original/"):
                    name = "previous/native/" + key.removeprefix("original/")
                elif key.startswith("with_matches/"):
                    name = "same_inputs/native/" + key.removeprefix("with_matches/")
            elif lane == "hand_direct":
                if key.startswith(("original/", "with_matches/")):
                    name = "hand/" + key
            elif lane != "transfer":
                name = lane + "/" + key
            if name in combined and not np.array_equal(combined[name], v):
                raise ValueError(
                    f"Different numerical results for registered method {name}"
                )
            combined[name] = v
    return combined


def verify_release(jump):
    seal = jump / "joint_numeric_seal.json"
    rec = json.loads(seal.read_text())
    if set(rec["sites"]) != {"5", "10"} or not rec["nominee"]:
        raise ValueError("Both original receiving laboratories must be sealed")
    for rel, sha in rec["dependencies"].items():
        if (
            not (jump / rel).resolve().is_relative_to(jump.resolve())
            or digest(jump / rel) != sha
        ):
            raise ValueError("Blinded issue dependency differs")
    for site in [5, 10]:
        with np.load(
            jump / "issued" / str(site) / "forecasts.npz", allow_pickle=False
        ) as fields:
            if (
                rec["nominee"] not in fields["names"].tolist()
                or not np.isfinite(fields["values"]).all()
            ):
                raise ValueError("Incomplete nominated field")
    return digest(seal)


def seal(jump):
    source = jump / "source_roster.json"
    roster = json.loads(source.read_text())
    nomfile = jump / "nomination.json"
    nom = json.loads(nomfile.read_text())
    plan = jump / "optical_protocol.json"
    pub = jump / "current_models/plan_receipt.json"
    roots = [source, jump / "registration.json", plan, pub, nomfile]
    if nom["jump_roster_sha256"] != digest(source) or nom[
        "optical_protocol_sha256"
    ] != digest(plan):
        raise ValueError("Historical selection differs")
    out = {}
    for site in [5, 10]:
        ids = [r["id"] for r in roster if r["site"] == site and r["role"] == "held"]
        fields = {}
        for lane in CLASSES:
            d = jump / "stages" / lane / str(site)
            p = d / "forecasts.npz"
            i = d / "inputs.json"
            r = d / "receipt.json"
            receipt = json.loads(r.read_text())
            if (
                receipt["forecast_sha256"] != digest(p)
                or receipt["inputs_sha256"] != digest(i)
                or receipt["source_roster_sha256"] != digest(source)
            ):
                raise ValueError(f"Changed forecast or inputs at {lane}/{site}")
            with np.load(p, allow_pickle=False) as bank:
                if bank["ids"].tolist() != ids or len(
                    set(bank["names"].tolist())
                ) != len(bank["names"]):
                    raise ValueError("Method roster differs")
                fields[lane] = dict(
                    zip(bank["names"].tolist(), bank["values"], strict=True)
                )
            roots.extend((p, i, r))
        combined = collect_fields(fields)
        if nom["nominee"] not in combined:
            raise ValueError("Historical nominee absent")
        result = write_forecasts(jump / "issued" / str(site), ids, combined)
        out[str(site)] = {
            "fields": len(ids),
            "methods": len(combined),
            "classes": list(CLASSES),
        }
        roots.append(result)
    protected_json(
        jump / "joint_numeric_seal.json",
        {
            "nominee": nom["nominee"],
            "sites": out,
            "dependencies": {str(p.relative_to(jump)): digest(p) for p in roots},
        },
    )
    return verify_release(jump)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jump", type=Path)
    args = parser.parse_args()
    print(seal(args.jump))
