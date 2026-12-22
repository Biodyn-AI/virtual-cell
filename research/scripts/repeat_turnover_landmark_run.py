"""Issue independent blinded protein forecasts and retain original-study release order."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from repeat_turnover_landmark_predict import PUBLIC
from repeat_turnover_landmark_score import opened
from repeat_turnover_landmark_source import F48, HOURS, PROSPECTS
from repeat_turnover_transfer37_run import native_runtime, public_config

F52 = "2026-12-07-repeat-turnover-abundance-external"


def run(root, stage, host):
    repro = root / "repro"
    checks = root / "checks"

    def execute(program, args, label, env=None):
        with (checks / (label + ".log")).open("ab") as log:
            proc = subprocess.run(
                [
                    "nice",
                    "-n",
                    "12",
                    sys.executable,
                    "-P",
                    "-u",
                    str(repro / program),
                    str(root),
                    *args,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                check=False,
            )
        return proc.returncode

    registered = os.environ.copy()
    registered["PYTHONPATH"] = str(repro)
    registered.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1"
    )
    if stage == "native":
        for site in ("dundee", "zurich"):
            if site == "zurich":
                while not (
                    root.parent / PROSPECTS / "PXD004880/native_source.json"
                ).exists():
                    if opened(root):
                        raise ValueError(
                            "Original measurement release preceded native inputs"
                        )
                    time.sleep(20)
            for part in ("early", "local"):
                if not (root / (site + "_" + part + ".json")).is_file():
                    code = execute(
                        "repeat_turnover_landmark_source.py",
                        [site, part],
                        site + "_" + part,
                        registered,
                    )
                    if code:
                        raise RuntimeError(
                            f"Native {site} {part} projection failed, exit {code}"
                        )
            if (root / "models" / (site + "_classical.json")).exists():
                continue
            for _ in range(24):
                if opened(root):
                    raise ValueError(
                        "Original measurement release preceded conventional forecasts"
                    )
                code = execute(
                    "repeat_turnover_landmark_predict.py",
                    [site, "classical", "--host", host],
                    site + "_classical",
                    registered,
                )
                if code == 0:
                    break
                # Only connectivity failures can be retried on unchanged masked inputs.
                log = (checks / (site + "_classical.log")).read_text(errors="replace")[
                    -8000:
                ]
                if "exit status 255" not in log and "TimeoutExpired" not in log:
                    raise RuntimeError(f"Remote numerical fit failed at {site}")
                time.sleep(30)
            else:
                raise RuntimeError(
                    f"Remote numerical fit remained unreachable at {site}"
                )
        return
    if stage == "boosted":
        # The verified native packages for this secondary bank are in the external
        # CPU runtime. Wait for source processing to release its local memory first.
        while not all(
            (root / "models" / (s + "_classical.json")).exists() for s in HOURS
        ):
            if opened(root):
                raise ValueError("Original measurements preceded the boosted bank")
            time.sleep(20)
        tree_env = registered.copy()
        tree_env["PYTHONPATH"] = os.pathsep.join(
            map(
                str, [repro, root.parent / "2026-12-06-repeat-drug/tabicl/tree_runtime"]
            )
        )
        for site in HOURS:
            if (root / "models" / (site + "_boosted.json")).exists():
                continue
            rc = execute(
                "repeat_turnover_landmark_boost.py", [site], site + "_boosted", tree_env
            )
            if rc:
                raise RuntimeError(f"Boosted receiving controls failed at {site}")
        return
    if stage == "public":
        while not (
            (root.parent / F52 / "preseal.json").exists()
            and all((root / "models" / (s + "_classical.json")).exists() for s in HOURS)
        ):
            if opened(root):
                raise ValueError("Original release arrived before the new public field")
            time.sleep(20)
        cfg, cache = public_config(root.parent)
        for task in PUBLIC:
            deps, weight = cfg[task]
            env = registered.copy()
            env.update(
                PYTHONPATH=os.pathsep.join(map(str, [repro, *deps])),
                HF_HUB_CACHE=str(cache / "hub"),
                HF_HUB_OFFLINE="1",
                **native_runtime(sys.platform, task),
            )
            for s in HOURS:
                if (root / "models" / (s + "_" + task + ".json")).exists():
                    continue
                if opened(root):
                    raise ValueError(
                        "Original release arrived before conditional numeric freeze"
                    )
                rc = execute(
                    "repeat_turnover_landmark_predict.py",
                    [s, task, "--weights", str(weight)],
                    s + "_" + task,
                    env,
                )
                if rc:
                    raise RuntimeError(f"Published {s} {task} fit failed, exit {rc}")
        while not all(
            (root / "models" / (s + "_boosted.json")).exists() for s in HOURS
        ):
            if opened(root):
                raise ValueError(
                    "Original measurements preceded the complete boosted field"
                )
            time.sleep(20)
        rc = execute(
            "repeat_turnover_landmark_score.py", ["seal"], "numeric_seal", registered
        )
        if rc:
            raise RuntimeError("External two-site seal failed")
        return
    original = root.parent / F48
    while not (
        (root / "release.json").exists() and (original / "release.json").exists()
    ):
        time.sleep(20)
    for s in HOURS:
        if not (root / (s + "_truth.json")).exists():
            rc = execute(
                "repeat_turnover_landmark_source.py",
                [s, "truth"],
                s + "_held",
                registered,
            )
            if rc:
                raise RuntimeError(f"Late native projection failed at {s}")
    rc = execute(
        "repeat_turnover_landmark_score.py",
        ["score"],
        "official_physical_score",
        registered,
    )
    if rc:
        raise RuntimeError("External two-site scoring failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", choices=("native", "boosted", "public", "finish"))
    cli.add_argument("--host", default="ihor1")
    opt = cli.parse_args()
    run(opt.root, opt.stage, opt.host)
