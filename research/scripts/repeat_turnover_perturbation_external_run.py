"""Issue and verify a donor-aware transfer of the earlier paired treatment-effect benchmark."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from repeat_peptide_turnover_transfer_fit import PUBLIC
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_donor import run as donor
from repeat_turnover_perturbation import issue as paired_issue
from repeat_turnover_perturbation import prepare as paired_features
from repeat_turnover_perturbation_external_score import (
    F45,
    receipt_registry,
    score,
    seal,
    source_roster,
)
from repeat_turnover_perturbation_projection import ARMS, project
from repeat_turnover_perturbation_run import classical
from repeat_turnover_sparse_source import save_json
from repeat_turnover_transfer37_fit import features
from repeat_turnover_transfer37_fit import issue as original_issue
from repeat_turnover_transfer37_run import lower_remote, native_runtime, public_config


def fit(root, label, budget, task, weight, host):
    if (root / "release.json").exists():
        raise ValueError("Held peptide release already closed")
    if budget == "paired":
        if task == "classical":
            classical(root, label, host, source_root=root)
        else:
            paired_issue(root, label, task, weight, source_root=root)
        return
    if task == "features":
        path = root / (label + "_6h_peptides.npz")
        import json

        expected = json.loads((root / (label + "_blind.json")).read_text())[
            "peptide_sha256"
        ]
        features(
            root,
            label,
            historical_sources=source_roster(),
            peptide_archive=path,
            peptide_sha=expected,
        )
        return
    if task == "donor":
        donor(root, label)
        return
    if budget == "lower" and task == "classical" and host != "local":
        lower_remote(root, label, host)
        return
    original_issue(root, label, budget, task, weight, None if host == "local" else host)


def run(root, host):
    cfg, cache = public_config(root.parent)
    code = root / "repro"

    def component(label, budget, task, machine):
        if budget == "lower":
            folder = root / "models"
            key = "donor_controls" if task == "donor" else task
        elif budget == "peptide":
            folder = root / "peptide/models"
            key = task
        else:
            folder = root / "models"
            key = task
        target = folder / (label + "_" + key + ".npz")
        if task == "features":
            target = root / "peptide/models" / (label + "_time_controls.json")
        if target.is_file():
            return
        deps, weight = cfg[task]
        env = os.environ.copy()
        env.update(
            PYTHONPATH=os.pathsep.join(map(str, [code, *deps])),
            HF_HUB_CACHE=str(cache / "hub"),
            HF_HUB_OFFLINE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            **native_runtime(sys.platform, task),
        )
        cmd = [
            sys.executable,
            "-P",
            str(code / "repeat_turnover_perturbation_external_run.py"),
            str(root),
            "fit",
            "--site",
            label,
            "--budget",
            budget,
            "--task",
            task,
            "--host",
            machine,
        ]
        if weight:
            cmd.extend(["--weights", str(weight)])
        if task in PUBLIC:
            cmd = ["nice", "-n", "15", *cmd]
        with (root / "checks" / (label + "_" + budget + "_" + task + ".log")).open(
            "ab"
        ) as log:
            print("Issuing", label, budget, task, machine, flush=True)
            out = subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        if out.returncode and machine != "local" and task == "classical":
            component(label, budget, task, "local")
            return
        out.check_returncode()
        save_json(
            root / "checks" / (label + "_" + budget + "_" + task + "_issued.json"),
            {"host": machine, "forecast": digest(target)},
        )

    save_json(root / "history_registry.json", receipt_registry(root))
    built = set()
    while len(built) < len(ARMS):
        for site, arms in ARMS.items():
            if site in built or not all(
                (root / (a + "_local.json")).exists() for a in arms
            ):
                continue
            for arm in arms:
                for budget, task in (
                    ("lower", "features"),
                    ("lower", "donor"),
                    ("lower", "classical"),
                    ("peptide", "classical"),
                ):
                    component(
                        arm, budget, task, host if task == "classical" else "local"
                    )
            if not (root / (site + "_features.npz")).is_file():
                paired_features(root, site, arm_root=root, arm_sites=arms)
            component(site, "paired", "classical", host)
            built.add(site)
        if len(built) < len(ARMS):
            time.sleep(20)
    # Earlier prospective panels retain the two available local public-model slots.
    while not (root.parent / F45 / "preseal.json").exists():
        time.sleep(20)
    for task in ("boosted", *PUBLIC):
        for site, arms in ARMS.items():
            if task != "boosted":
                component(site, "paired", task, "local")
            for arm in arms:
                component(arm, "lower", task, "local")
                if task != "boosted":
                    component(arm, "peptide", task, "local")
    while not (root.parent / F45 / "scores.json").exists():
        time.sleep(20)
    seal(root)
    for site, arms in ARMS.items():
        if not all((root / (s + "_truth.json")).exists() for s in arms):
            project(root, site, "truth")
    score(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("mode", choices=("run", "fit"))
    cli.add_argument("--site")
    cli.add_argument("--budget", choices=("paired", "lower", "peptide"))
    cli.add_argument("--task")
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--host", default="ihor1")
    a = cli.parse_args()
    if a.mode == "run":
        run(a.root, a.host)
    else:
        fit(a.root, a.site, a.budget, a.task, a.weights, a.host)
