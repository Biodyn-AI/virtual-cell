"""Transfer the registered protein retention controls to the two Babraham group measurements."""

import argparse
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import prepare
from repeat_turnover_multichemistry_donor import run as donor_controls
from repeat_turnover_sparse_source import save_json
from repeat_turnover_transfer37_run import lower_remote


def same_local_roster(sample, features):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = np.nanmedian(sample["late_cal"], axis=1)
    if np.isfinite(sample["late_cal"][~sample["anchor"]]).any() or not np.array_equal(
        sample["ids"], features["ids"]
    ):
        raise ValueError("Protein identity or masking differs")
    if (
        not np.array_equal(expected, features["y"], equal_nan=True)
        or not np.array_equal(~sample["anchor"], features["test"])
        or not np.array_equal(
            np.isfinite(expected) & sample["anchor"], features["train"]
        )
    ):
        raise ValueError("Calibration or query roster differs from its fixed source")


def issue(root, level, host):
    site = f"author_group_ms{level}"
    receipt = json.loads((root / "author_group_calibration.json").read_text())
    local = root / f"{site}_local.npz"
    if (
        digest(local) != receipt["levels"][str(level)]["sha256"]
        or (root / "release.json").exists()
    ):
        raise ValueError("Local calibration file changed or receiving labels released")
    form = (
        root.parent / "2026-12-07-repeat-turnover-multichemistry/donor_controls_plan.md"
    )
    copied = root / form.name
    if not copied.exists():
        shutil.copyfile(form, copied)
    if digest(form) != digest(copied):
        raise ValueError("Original culture calibration protocol changed")
    models = root / "models"
    inputs = models / f"{site}_features.npz"
    if not inputs.exists():
        prepare(root, site)
    with np.load(local) as sample, np.load(inputs) as design:
        same_local_roster(sample, design)
        queries = design["ids"][design["test"]]
        anchors = design["ids"][design["train"]]
    donor_file = models / f"{site}_donor_controls.npz"
    if not donor_file.is_file():
        donor_controls(root, site)
    traditional = models / f"{site}_classical.npz"
    if not traditional.is_file():
        lower_remote(root, site, host, memory_limit_mb=500)
    summary = {
        "queries": len(queries),
        "calibration": len(anchors),
        "historical_protocol": "original Family 27",
        "source_sha256": digest(local),
        "features_sha256": digest(inputs),
        "models": {},
    }
    for path in (donor_file, traditional):
        with np.load(path) as bank:
            if (
                not np.array_equal(bank["ids"], queries)
                or not np.array_equal(bank["train_ids"], anchors)
                or len(set(bank["names"])) != len(bank["names"])
                or bank["values"].shape != (len(queries), len(bank["names"]))
                or not np.isfinite(bank["values"]).all()
            ):
                raise ValueError("Frozen bank incomplete or issued on different groups")
            summary["models"][path.name] = {
                "sha256": digest(path),
                "count": len(bank["names"]),
            }
    save_json(models / f"{site}_conventional_review.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("level", type=int, choices=(1, 2))
    cli.add_argument("host")
    args = cli.parse_args()
    print(json.dumps(issue(args.root, args.level, args.host), indent=2))
