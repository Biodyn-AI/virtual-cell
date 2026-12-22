#!/usr/bin/env python3
"""Run upstream Human2 metabolic tasks with a pinned native RAVEN helper.

The task compiler is upstream code. This driver adds provenance, solver limits,
and a check that expected infeasibility was not actually an inconclusive solve.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import tarfile
import time
import urllib.request
import warnings

import cobra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.metabolism import classify_task_status
from reproduce_metabolism import ASSETS, HUMAN_GEM_PIN, acquire_asset

RAVEN_PIN = "5d64a6599ac2541dec0bd7868e9428814da9ec87"
RAVEN_URL = f"https://codeload.github.com/CompMetEng/raven-toolbox/tar.gz/{RAVEN_PIN}"
SOLVER_TIMEOUT_SECONDS = 15


def acquire_raven_source(directory: Path) -> dict:
    """Cache only the pinned package source and license, never its large tools/data."""
    manifest_path = directory / "source_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["commit"] != RAVEN_PIN:
            raise ValueError("Cached RAVEN source has a different commit.")
        for relative, checksum in manifest["file_sha256"].items():
            if hashlib.sha256((directory / relative).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Cached RAVEN source changed: {relative}")
        return manifest
    with urllib.request.urlopen(RAVEN_URL, timeout=90) as response:
        archive = response.read(3 * 1024 * 1024 + 1)
    if len(archive) > 3 * 1024 * 1024:
        raise ValueError("Pinned RAVEN archive exceeds the 3 MiB acquisition limit.")
    directory.mkdir(parents=True, exist_ok=True)
    checksums = {}
    total_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as handle:
        for member in handle.getmembers():
            if not member.isfile():
                continue
            relative = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            if ".." in relative.parts or relative.is_absolute():
                raise ValueError("Unexpected archive path.")
            if not (str(relative).startswith("src/raven_toolbox/") or str(relative) in {"LICENSE", "pyproject.toml", "README.md"}):
                continue
            content = handle.extractfile(member).read()
            total_bytes += len(content)
            if total_bytes > 3 * 1024 * 1024:
                raise ValueError("Selected RAVEN source exceeds the 3 MiB disk limit.")
            destination = directory / str(relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            checksums[str(relative)] = hashlib.sha256(content).hexdigest()
    if "src/raven_toolbox/tasks/check.py" not in checksums:
        raise ValueError("Pinned source archive does not contain the native task helper.")
    manifest = {"repository": "CompMetEng/raven-toolbox", "commit": RAVEN_PIN,
                "version_from_pyproject": "3.0.0b2", "license": "GPL-3.0", "url": RAVEN_URL,
                "archive_sha256": hashlib.sha256(archive).hexdigest(), "selected_source_bytes": total_bytes,
                "file_sha256": checksums}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def probe_task_status(model, task) -> str:
    """Use the native task compiler on an isolated copy to observe actual LP status."""
    from raven_toolbox.manipulation.boundary import close_model_in_place
    from raven_toolbox.tasks.check import apply_task_constraints, task_name_maps

    working = model.copy()
    working.solver.configuration.timeout = SOLVER_TIMEOUT_SECONDS
    close_model_in_place(working)
    names, compartments = task_name_maps(working)
    _, error = apply_task_constraints(working, task, names, compartments)
    if error is not None:
        return "task_error"
    working.slim_optimize()
    return working.solver.status


def run_task_list(model, path: Path, expected_count: int) -> dict:
    """Execute native checks; independently classify non-feasible solver outcomes."""
    from raven_toolbox.tasks import check_tasks, parse_task_list

    tasks = parse_task_list(path)
    started = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        native_results = check_tasks(model, tasks, close_boundaries=True)
        rows = []
        for index, (task, native) in enumerate(zip(tasks, native_results, strict=True)):
            # Native feasible=True means status==optimal. Native feasible=False
            # also includes timeouts, so inspect those cases before granting a
            # pass to a task marked SHOULD FAIL.
            status = "optimal" if native.feasible else ("task_error" if native.error else probe_task_status(model, task))
            rows.append({"index": index, **asdict(native), "should_fail": task.should_fail,
                         "solver_status": status, "verdict": classify_task_status(task.should_fail, status)})
    passed = sum(row["verdict"] == "passed" for row in rows)
    return {"task_file": str(path), "expected_count": expected_count, "observed_count": len(rows),
            "passed_count": passed, "failed_count": sum(row["verdict"] == "failed" for row in rows),
            "indeterminate_count": sum(row["verdict"] == "indeterminate" for row in rows),
            "native_passed_count": sum(row["passed"] for row in rows),
            "all_expected_tasks_passed": len(rows) == expected_count and passed == expected_count,
            "elapsed_seconds": time.time() - started,
            "warnings": sorted({str(item.message) for item in caught}), "tasks": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    os.environ["RAVEN_PYTHON_AUTOFETCH"] = "0"
    sys.dont_write_bytecode = True
    source_dir = args.data_dir / "raven-source"
    source_manifest = acquire_raven_source(source_dir)
    sys.path.insert(0, str(source_dir / "src"))
    ASSETS["human2_verify_tasks.txt"] = ("SysBioChalmers/Human-GEM", HUMAN_GEM_PIN,
                                        "data/metabolicTasks/metabolicTasks_VerifyModel.txt", 5053, "5b30d4ef39f1862edc4a44ff3b4bda713051122e")
    provenance = {name: acquire_asset(name, args.data_dir)
                  for name in ("human2.xml", "human2_tasks.txt", "human2_verify_tasks.txt")}
    model = cobra.io.read_sbml_model(str(args.data_dir / "human2.xml"))
    model.solver = "glpk"
    model.solver.configuration.timeout = SOLVER_TIMEOUT_SECONDS
    timeout_copy = model.copy().solver.configuration.timeout
    if timeout_copy != SOLVER_TIMEOUT_SECONDS:
        raise RuntimeError("Solver timeout was not preserved when copying the model.")
    results = {}
    for label, name, count in (("essential", "human2_tasks.txt", 57), ("verification", "human2_verify_tasks.txt", 21)):
        print(f"Checking {label} tasks", flush=True)
        results[label] = run_task_list(model, args.data_dir / name, count)
        print(json.dumps({label: {key: results[label][key] for key in ("observed_count", "passed_count", "failed_count", "indeterminate_count")}}), flush=True)
    report = {"schema_version": 1, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "environment": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ("cobra", "numpy", "scipy", "swiglpk")}},
              "solver": {"backend": "glpk", "per_solve_timeout_seconds": SOLVER_TIMEOUT_SECONDS,
                         "timeout_preserved_in_model_copy": timeout_copy, "automatic_external_downloads": False},
              "provenance": provenance,
              "raven_source": {key: value for key, value in source_manifest.items() if key != "file_sha256"},
              "raven_file_manifest": str((source_dir / "source_manifest.json").resolve()),
              "validation_class": "upstream biochemical task regression; not independent or held-out biological prediction",
              "scope": "Task feasibility uses the native RAVEN compiler with closed boundaries; expected failures require actual infeasible solver status.",
              "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if all(result["all_expected_tasks_passed"] for result in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
