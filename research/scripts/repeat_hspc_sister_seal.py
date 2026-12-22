"""Seal distinct competing survival forecasts before releasing the sisters' later clocks."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from repeat_hspc_sister_source import sha

PARTS = ("classical", "TabICLv2", "TabDPT")


def check_bank(ids, names, survival, issued):
    if (list(ids) != list(issued) or len(set(ids)) != len(ids) or len(set(names)) != len(names)
            or not len(names) or survival.shape != (len(names), len(ids), 4)):
        raise ValueError("Invalid receiving roster or competitor field")
    if (not np.isfinite(survival).all() or np.any(survival < -1e-10) or np.any(survival > 1+1e-10)
            or np.any(np.diff(survival, axis=2)>1e-10)):
        raise ValueError("Nonmonotone or nonfinite survival forecast")


def early_ids(folder):
    with (folder / "source/early.csv").open() as stream:
        return [r["id"] for r in csv.DictReader(stream)]


def validate(folder, authorized):
    path = folder / "f42_joint_numeric_seal.json"
    if not authorized or sha(path) != authorized:
        raise ValueError("Unrecognized two-laboratory numerical seal")
    receipt = json.loads(path.read_text())
    for name, digest in receipt["files"].items():
        if sha(folder/name) != digest:
            raise ValueError(f"Sealed file changed: {name}")
    if receipt["family"] != 42 or receipt["sites"] != ["Paris adult", "Yale"]:
        raise ValueError("Wrong laboratory family")
    with np.load(folder / receipt["bank"]) as bank:
        check_bank(bank["ids"].tolist(), bank["names"].tolist(), bank["survival"], early_ids(folder))
        if receipt["nominee"] not in bank["names"]:
            raise ValueError("Nominee absent")
    return receipt


def seal(folder):
    target = folder / "f42_joint_numeric_seal.json"
    if target.exists():
        raise FileExistsError(target)
    registration = json.loads((folder/"source_registration.json").read_text())
    early = json.loads((folder/"source/early_receipt.json").read_text())
    if early["source_registration_sha256"] != sha(folder/"source_registration.json"):
        raise ValueError("Source registration changed")
    if not any(path.endswith("/protocol.md") and digest == sha(folder/"protocol.md")
               for path,digest in registration["files"].items()):
        raise ValueError("Source protocol changed")
    files = ["source_registration.json","protocol.md","source/early_receipt.json","selection.json",
             "public/registry.json", "public/comparator_receipt.json"]
    for name, digest in early["files"].items():
        if sha(folder/"source"/name) != digest:
            raise ValueError(f"Calibrating cohort or issued cells changed: {name}")
        files.append("source/"+name)
    weights = json.loads((folder/"public/registry.json").read_text())
    if sha(folder/"public"/weights["checkpoint"]) != weights["lfs_sha256"]:
        raise ValueError("Public classifier differs from the original release")
    ids = early_ids(folder)
    names, values = [], []
    for part in PARTS:
        files.append(part+".npz")
        with np.load(folder/(part+".npz")) as bank:
            check_bank(bank["ids"].tolist(),bank["names"].tolist(),bank["survival"],ids)
            names.extend(bank["names"].tolist())
            values.append(bank["survival"])
    combined = np.concatenate(values)
    check_bank(ids,names,combined,ids)
    bank = "forecasts.npz"
    np.savez_compressed(folder/bank,ids=ids,names=names,survival=combined)
    files.append(bank)
    files += [str(p.relative_to(folder)) for p in (folder/"repro").rglob("*.py")]
    files.extend(str(p.relative_to(folder)) for p in (folder/"repro/independent_reader").glob("*") if p.is_file())
    files.append("repro/historical/development.npz")
    nominee = json.loads((folder/"selection.json").read_text())["nominee"]
    identical = [n for n,s in zip(names,combined) if n!=nominee and np.max(np.abs(s-combined[names.index(nominee)])) < 1e-12]
    receipt={"family":42,"bank":bank,"nominee":nominee,"forecast_aliases_within_1e-12":identical,
             "methods":len(names),"sites":["Paris adult","Yale"],"issued":len(ids),
             "files":{f:sha(folder/f) for f in files}}
    target.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    validate(folder,sha(target))
    print(sha(target),nominee,len(ids),len(names),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    seal(cli.parse_args().folder)
