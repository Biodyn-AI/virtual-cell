"""Reproduce the two-receiving-lab zero-label capacity transfer from archived sources."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from repeat_capacity_lab_transfer import (
    CAPACITY,
    SITES,
    SOURCES,
    training_panel,
    transfer_prefix,
)
from repeat_dry_mass_provenance import snapshot
from repeat_fibroblast_respiration_data import sha


def main(root, code):
    a = root.parent
    repro = root / "repro"
    repro.mkdir(parents=True, exist_ok=True)
    # Freeze all Python imports before the first fit. Each new interpreter uses this snapshot.
    snapshot(
        root,
        code,
        ["repeat_capacity_lab_transfer_score.py", "run_capacity_lab_transfer.py"],
    )
    sealed = repro / "issuing_code"
    for source, dest in [
        (
            code / "repeat_fibroblast_respiration_domain.R",
            repro / "repeat_fibroblast_respiration_domain.R",
        ),
        (code / "run_capacity_lab_transfer.py", repro / "run.py"),
    ]:
        if dest.exists() and sha(dest) != sha(source):
            raise ValueError("A different program is already registered: " + dest.name)
        if not dest.exists():
            shutil.copyfile(source, dest)
    for site in SITES:
        key, arm, _ = SOURCES[site]
        # The preceding endpoint remains hidden until its own experiment has been sealed.
        while not (a / key / arm / site / "truth.json").exists():
            time.sleep(20)
        if not (root / site / "source_registry.json").exists():
            transfer_prefix(root, site)
        print(site, "six-cycle inputs ready", flush=True)
    if not (root / "Pooled/source_registry.json").exists():
        training_panel(root)
    historical = a / "2026-12-07-repeat-fibroblast-respiration"
    for old, new in [
        (historical / "source/OCR-Stats", root / "source/OCR-Stats"),
        (historical / "repro/R_library", repro / "R_library"),
        (root / "Pooled/calibration.csv", root / "Pooled/calibration_cycles.csv"),
    ]:
        new.parent.mkdir(exist_ok=True, parents=True)
        if not new.exists():
            new.symlink_to(old.resolve())
    foundation = a / "2026-12-06-repeat-painting/foundation"
    trees = a / "2026-12-06-repeat-drug/tabicl/tree_runtime"
    dpt = a / "2026-12-07-repeat-matrix/analog/tabdpt"
    kumo = a / "2026-12-07-repeat-drug-aml-followup/public_models"
    cache = Path(
        (a / "2026-12-07-repeat-motion/repro/cache_path.txt").read_text().strip()
    )
    models = {
        "classical": ([], None),
        "boosted": ([trees], None),
        "tabicl": (
            [foundation / "runtime"],
            foundation / "tabicl-regressor-v2-20260212.ckpt",
        ),
        "tabdpt": (
            [dpt / "official/src", dpt / "runtime", foundation / "runtime"],
            cache / "tabdpt1_3.safetensors",
        ),
    }
    for size in ("small", "medium", "large"):
        models["kumo_" + size] = (
            [foundation / "runtime", next(kumo.glob("structured-data-models-*"))],
            cache / "hub",
        )
    residual = root / "residual"
    residual.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_CACHE=str(cache / "hub"),
    )

    def run(label, statement, *params, libraries=()):
        args = [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; root=Path(sys.argv[1]); "
            + statement,
            str(root),
            *map(str, params),
        ]
        variables = dict(
            env, PYTHONPATH=os.pathsep.join(map(str, [sealed, *libraries]))
        )
        with (repro / (label + ".log")).open("ab") as log:
            subprocess.run(
                args, env=variables, check=True, stdout=log, stderr=subprocess.STDOUT
            )
        print(label, "complete", flush=True)

    if not (root / "models/Pooled_physiology.npz").exists():
        run(
            "physiology",
            "from repeat_respiratory_capacity_model import prepare_capacity; prepare_capacity(root,'Pooled')",
        )
    if not (residual / "Pooled_source.json").exists():
        run(
            "residual_features",
            "from repeat_capacity_residual import features; features(root/'residual',root,'Pooled')",
        )
    if not (root / "models/Pooled_domain.npz").exists():
        run(
            "ocrstats_calibration",
            "from repeat_fibroblast_respiration_domain import run; run(root,'Pooled','prepare')",
        )
        with (repro / "ocrstats_native.log").open("ab") as log:
            subprocess.run(
                [
                    "Rscript",
                    str(repro / "repeat_fibroblast_respiration_domain.R"),
                    str(root),
                    "Pooled",
                ],
                env=env,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        run(
            "ocrstats_forecast",
            "from repeat_fibroblast_respiration_domain import run; run(root,'Pooled','issue')",
        )
    for name, (libraries, weight) in models.items():
        weight = str(weight) if weight else ""
        if (
            name in ("tabicl", "kumo_small", "kumo_medium")
            and not (residual / ("Pooled_" + name + ".npz")).exists()
        ):
            run(
                "residual_" + name,
                "from repeat_capacity_residual import fit; fit(root/'residual','Pooled',sys.argv[2],Path(sys.argv[3]))",
                name,
                weight,
                libraries=libraries,
            )
        for folder in (root, root / "basal_only"):
            if not (folder / "models" / ("Pooled_" + name + ".npz")).exists():
                run(
                    folder.name + "_" + name,
                    "from repeat_fibroblast_respiration_fit import run; "
                    "run(Path(sys.argv[2]),'Pooled',sys.argv[3],Path(sys.argv[4]) if sys.argv[4] else None,estimate_calibration_error=False)",
                    folder,
                    name,
                    weight,
                    libraries=libraries,
                )
    while not (a / CAPACITY / "joint_seal.json").exists():
        time.sleep(20)
    run(
        "seal",
        "from repeat_capacity_lab_transfer_score import issue; print(issue(root))",
    )
    for site in SITES:
        if not (root / site / "truth.json").exists():
            run(
                "release_" + site,
                "from repeat_capacity_lab_transfer import release; release(root,sys.argv[2])",
                site,
            )
    run("score", "from repeat_capacity_lab_transfer_score import score; score(root)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    main(args.root.resolve(), Path(__file__).resolve().parent)
