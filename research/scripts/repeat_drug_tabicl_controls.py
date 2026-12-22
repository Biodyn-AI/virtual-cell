"""Run the frozen conventional dose models on the reserve with two outcome-free replay controls."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from repeat_drug_data import digest, write_json
from repeat_drug_dose_review import seal
from repeat_drug_dose_robust import predict


def run(root, panel):
    stage = root / "tabicl" / panel
    dst = stage / "controls"
    dst.mkdir(exist_ok=True)
    code = dst / "frozen_code"
    code.mkdir(exist_ok=True)
    for name in ("repeat_drug_dose.py", "repeat_drug_dose_robust.py"):
        original = root / panel / "frozen_code" / name
        if digest(original) != digest(Path(__file__).with_name(name)):
            raise ValueError(f"Archived predictor changed: {name}")
        shutil.copy2(original, code / name)
    src = stage / "conventional_inputs.npz"
    if digest(src) != json.loads((stage / "inputs.sha256.json").read_text())[src.name]:
        raise ValueError("Masked controls inputs changed")
    with np.load(src) as saved:
        base = dict(saved)
    # Use one old query per study as a numerical sentinel. It has no revealed label.
    with np.load(root / panel / "inputs.npz") as old:
        ids = np.where(~old["training"])[0]
        sent = [ids[old["site"][ids] == s][0] for s in np.unique(old["site"])]
        d = {k: np.concatenate([v, old[k][sent]]) for k, v in base.items()}
    np.savez_compressed(dst / "inputs.npz", **d)
    if not np.isnan(d["target_train"][~d["training"]]).all():
        raise ValueError("Controls received a held target")
    bank = predict(d)
    np.savez_compressed(dst / "forecasts.npz", **bank)
    shutil.copy2(root / "tabicl/frozen_plan.md", dst / "frozen_plan.md")
    shutil.copy2(stage / "reserve_roster.json", dst / "truth_roster.json")
    write_json(
        dst / "cohort.json",
        {
            "reserve_queries": int((~base["training"]).sum()),
            "replay_sentinels": len(sent),
        },
    )
    seal(dst)
    with np.load(dst / "forecasts.npz") as archive:
        bank = dict(archive)
    with np.load(root / panel / "forecasts.npz") as arch:
        if list(arch["names"]) != list(bank["names"]):
            raise ValueError("Reference model bank differs")
        key = lambda b, i: (b["sites"][i], b["families"][i], b["drugs"][i])
        lookup = {key(arch, i): i for i in range(len(arch["sites"]))}
        col = [
            lookup[key(bank, i)]
            for i in range(len(bank["sites"]) - len(sent), len(bank["sites"]))
        ]
        diff = np.abs(
            bank["values"][:, -len(sent) :].astype(float) - arch["values"][:, col]
        )
        names = bank["names"].tolist()
    meta = {
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "sentinel_families": bank["families"][-len(sent) :].tolist(),
        "max_abs_difference_per_method": dict(zip(names, diff.max(1).tolist())),
    }
    write_json(dst / "historical_replay.json", meta)
    bank["values"] = bank["values"][:, : -len(sent)]
    for k in ("sites", "families", "drugs"):
        bank[k] = bank[k][: -len(sent)]
    np.savez_compressed(stage / "controls.npz", **bank)
    print(
        panel,
        bank["values"].shape,
        meta["max_abs_difference_per_method"]["robust_stack"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("panel")
    a = p.parse_args()
    run(a.root, a.panel)
