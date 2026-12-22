"""Issue remaining public protein forecasts in the next free local slot, then score both sites."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from repeat_peptide_turnover_transfer_fit import PUBLIC
from repeat_turnover_perturbation import ORIGINAL, issue
from repeat_turnover_perturbation_abundance_external import ARMS, F48
from repeat_turnover_perturbation_abundance_score import score, seal
from repeat_turnover_transfer37_run import native_runtime, public_config


def run(root):
    source = root.parent / F48
    klass = [
        root / "models" / (s + "_" + k + ".npz")
        for s in ARMS
        for k in ("abundance", "classical")
    ]
    original = root.parent / ORIGINAL
    cfg, cache = public_config(root.parent)
    for task in PUBLIC:
        deps, weights = cfg[task]
        env = os.environ.copy()
        env.update(
            PYTHONPATH=os.pathsep.join(map(str, [root / "repro", *deps])),
            HF_HUB_CACHE=str(cache / "hub"),
            HF_HUB_OFFLINE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            **native_runtime(sys.platform, task),
        )
        for site in ARMS:
            dest = root / "models" / (site + "_" + task + ".npz")
            if dest.exists():
                continue
            while not (
                all(p.exists() for p in klass) and (original / "release.json").exists()
            ):
                if (source / "release.json").exists():
                    raise ValueError(
                        "Original measurement release preceded all forecasts"
                    )
                time.sleep(20)
            print("Issuing", site, task, flush=True)
            with (root / "checks" / (site + "_" + task + ".log")).open("ab") as log:
                subprocess.run(
                    [
                        "nice",
                        "-n",
                        "15",
                        sys.executable,
                        "-P",
                        str(
                            root / "repro/repeat_turnover_perturbation_abundance_run.py"
                        ),
                        str(root),
                        "one",
                        "--site",
                        site,
                        "--task",
                        task,
                        "--weights",
                        str(weights),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    seal(root)
    while not all(
        (source / (arm + "_truth.json")).exists() for aa in ARMS.values() for arm in aa
    ):
        time.sleep(20)
    score(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("run", "one"))
    cli.add_argument("--site", choices=ARMS)
    cli.add_argument("--task", choices=PUBLIC)
    cli.add_argument("--weights", type=Path)
    a = cli.parse_args()
    if a.stage == "run":
        run(a.root)
    else:
        issue(a.root, a.site, a.task, a.weights, source_root=a.root.parent / F48)
