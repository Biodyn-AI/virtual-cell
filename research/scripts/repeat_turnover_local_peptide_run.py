"""Run the extra peptide comparison alongside the independent and higher-priority original release."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from repeat_turnover_local_peptide_fit import PUBLIC
from repeat_turnover_local_peptide_score import score, seal
from repeat_turnover_local_peptide_source import ORIGINAL, SITES, acquire
from repeat_turnover_transfer37_run import native_runtime, public_config


def run(root, host):
    previous = root.parent / ORIGINAL
    cfg, cache = public_config(root.parent)
    for site in SITES:
        needed = [
            previous / (site + "_local.json"),
            previous / "peptide/models" / (site + "_peptides.json"),
        ]
        while not all(p.is_file() for p in needed):
            if (previous / "release.json").exists():
                raise ValueError(
                    "The original receiving release closed before enrollment"
                )
            time.sleep(20)
        if not (root / (site + "_peptides.json")).is_file():
            acquire(root, site)

    def fit(site, task):
        target = root / "models" / (site + "_" + task + ".json")
        if target.is_file():
            return
        if (previous / "release.json").exists():
            raise ValueError(
                "The original receiving release closed before full comparator issuance"
            )
        deps, weight = cfg[task] if task in PUBLIC else ([], None)
        code = root / "repro"
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(map(str, [code, *deps])),
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            HF_HUB_CACHE=str(cache / "hub"),
            HF_HUB_OFFLINE="1",
        )
        env.update(native_runtime(sys.platform, task))
        cmd = [
            sys.executable,
            "-P",
            str(code / "repeat_turnover_local_peptide_fit.py"),
            str(root),
            site,
            task,
            "--host",
            host,
        ]
        if weight:
            cmd.extend(["--weights", str(weight)])
        # Run at most one local foundation fit. The original F37 issuer is independent
        # and has normal scheduling priority, including during any new receiving comparison.
        if task in PUBLIC:
            cmd = ["nice", "-n", "15", *cmd]
        print("Issuing", site, task, flush=True)
        with (root / "checks" / (site + "_" + task + ".log")).open("ab") as log:
            subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )

    for task in ("paired", "classical", *PUBLIC):
        for site in SITES:
            fit(site, task)
    seal(root)
    while not all((previous / (s + "_truth.json")).is_file() for s in SITES):
        time.sleep(20)
    score(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--host", default="ihor1")
    a = cli.parse_args()
    run(a.root, a.host)
