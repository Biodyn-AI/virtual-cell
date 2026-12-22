#!/usr/bin/env python3
"""Reproduce the pinned BioModels Kok2020 IFN-alpha reference protocol."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.interferon import audit_sbml, compare_states, read_protocol, simulate_native

REVISION_ROOT = "https://www.biomodels.org/services/download/get-files/MODEL2005110001/9/"
JOURNAL_URL = "https://static-content.springer.com/esm/art%3A10.15252%2Fmsb.20198955/MediaObjects/44320_2020_BFMSB198955_MOESM16_ESM.xml"
ASSETS = {
    "Model_EV1.xml": (JOURNAL_URL, 154875, "62726a12563d6dd49bfc8ca475b2fed8e0f7237b8569135deb069fd5bad1a6af"),
    "Kok2020.xml": (REVISION_ROOT + "Kok2020.xml", 284299, "c7a250095a6fa819427545c764ec958df79e16805480cda029aa8a41de51f0ea"),
    "Kok2020.sedml": (REVISION_ROOT + "Kok2020.sedml", 86877, "4dd15f3c845cbb4c9b5f22fce729a151cacf18dc0d0460c8fa7a54eac8165b0b"),
    "curation_notes.txt": (REVISION_ROOT + "curation_notes.txt", 260, "a3a78bd66be92ee46b1588855edb4c389a8c9802c197014c45c7c75c4c0a41f4"),
    "metadata.rdf": (REVISION_ROOT + "metadata.rdf", 2640, "4d762dec7455a2e94e6634e99dff80cbf5eb477ac3f98b2463e06944a657bb05"),
}


def file_record(path: Path) -> dict:
    content = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def acquire_assets(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (url, size, digest) in ASSETS.items():
        target = directory / name
        if not target.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read(size + 1)
            if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Pinned upstream verification failed for {name}.")
            target.write_bytes(content)
        record = file_record(target)
        if record["bytes"] != size or record["sha256"] != digest:
            raise ValueError(f"Cached pinned upstream verification failed for {name}.")
        manifest[name] = {**record, "url": url}
    return manifest


def summarize(run: dict) -> dict:
    trajectory, identifiers = run["trajectory"], run["species_ids"]
    summaries = {}
    for name in ["IFN", "aRecIFN", "pSTAT1dimn", "pSTAT1pSTAT2n", "ISGF3n",
                 "STAT1mRNA", "STAT2mRNA", "IRF9mRNA", "USP18", "SOCS1", "SOCS3"]:
        signal = trajectory[:, identifiers.index(name) + 1]
        summaries[name] = {"initial_source_coordinate": float(signal[0]),
                           "final_source_coordinate": float(signal[-1]),
                           "maximum_source_coordinate": float(np.max(signal)),
                           "maximum_sample_time_h": float(trajectory[int(np.argmax(signal)), 0])}
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/interferon"))
    parser.add_argument("--output", type=Path, default=Path("results/interferon_baseline.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    project = Path(__file__).resolve().parents[1]
    project_bytes = sum(path.stat().st_size for path in project.rglob("*") if path.is_file())
    if project_bytes > 1024 ** 3 or shutil.disk_usage(project).free < 1024 ** 3:
        raise RuntimeError("Preserve the 1 GiB project guard and 1 GiB free disk before execution.")
    assets = acquire_assets(args.artifacts)
    original = audit_sbml(args.artifacts / "Model_EV1.xml")
    curated = audit_sbml(args.artifacts / "Kok2020.xml")
    if any(item["species_count"] != 41 or item["reaction_count"] != 75 or item["events_count"] != 0 or
           item["initial_assignments_count"] != 0 for item in [original, curated]):
        raise ValueError("The pinned model inventory/protocol assumptions changed.")
    if original["rules_count"] != 0 or curated["rules_count"] != 7:
        raise ValueError("Unexpected original/curated observable rules.")
    original_initials = {item["id"]: item["initial_concentration"] for item in original["species"]}
    curated_initials = {item["id"]: item["initial_concentration"] for item in curated["species"]}
    if original_initials != curated_initials or curated_initials["IFN"] != 50000:
        raise ValueError("Original and curated initialization no longer match.")
    protocol = read_protocol((args.artifacts / "Kok2020.sedml").read_text())
    if protocol["ifn_source_coordinates"] != [0, 100, 1000, 50000] or protocol["end_source_time"] != 24 or protocol["number_of_steps"] != 1000:
        raise ValueError("Pinned native SED-ML conditions changed.")
    # This is the curator's discrete operational mapping, not a concentration
    # unit conversion. It cannot be extrapolated to arbitrary physical doses.
    experimental_labels = {0: 0, 100: 2.8, 1000: 28, 50000: 1400}
    conditions, trace_arrays, raw_runs = [], {}, {}
    for coordinate in protocol["ifn_source_coordinates"]:
        primary = simulate_native(args.artifacts / "Kok2020.xml", protocol, coordinate)
        tighter = simulate_native(args.artifacts / "Kok2020.xml", protocol, coordinate, tighter=True)
        if primary["species_ids"] != tighter["species_ids"]:
            raise ValueError("Native state order changed between runs.")
        convergence = compare_states(primary["trajectory"], tighter["trajectory"], primary["species_ids"])
        conditions.append({"ifn_initial_source_coordinate": coordinate,
                           "curator_experimental_label_pM": experimental_labels[coordinate],
                           "settings": primary["settings"], "tighter_settings": tighter["settings"],
                           "summary": summarize(primary), "full_state_convergence": convergence,
                           "all_states_finite": bool(np.all(np.isfinite(primary["trajectory"]))),
                           "minimum_sampled_source_coordinate": float(np.min(primary["trajectory"][:, 1:]))})
        trace_arrays[f"ifn_{int(coordinate)}"] = primary["trajectory"]
        raw_runs[coordinate] = primary
    paper_run = simulate_native(args.artifacts / "Model_EV1.xml", protocol, 50000)
    reference_run = raw_runs[50000]
    if set(paper_run["species_ids"]) != set(reference_run["species_ids"]):
        raise ValueError("Original/curated state identifiers differ.")
    paper_aligned = paper_run["trajectory"][:, [0] + [paper_run["species_ids"].index(name) + 1 for name in reference_run["species_ids"]]]
    variant_comparison = compare_states(reference_run["trajectory"], paper_aligned, reference_run["species_ids"])
    zero = raw_runs[0]
    inactive_ids = ["IFN", "aRecIFN", "pSTAT1dimc", "pSTAT1dimn", "pSTAT1pSTAT2c", "pSTAT1pSTAT2n", "ISGF3c", "ISGF3n"]
    zero_max = {name: float(np.max(np.abs(zero["trajectory"][:, zero["species_ids"].index(name) + 1]))) for name in inactive_ids}
    zero_control = {"maximum_abs_source_coordinates": zero_max,
                    "threshold_source_units": 1e-10, "passed": all(value <= 1e-10 for value in zero_max.values()),
                    "interpretation": "Native zero-input reaction-network control, not a cell-wide biological validation."}
    trajectory = args.artifacts / "native_protocol_traces.npz"
    np.savez_compressed(trajectory, species_ids=np.asarray(reference_run["species_ids"]), **trace_arrays)
    report = {
        "schema_version": 1, "module": "human_liver_ifnalpha_jakstat", "upstream": {
            "paper_doi": "10.15252/msb.20198955", "submission_id": "MODEL2005110001",
            "curated_id": "BIOMD0000000959", "biomodels_revision": 9,
            "biomodels_license": "CC0-1.0", "journal_article_license": "CC-BY-4.0",
            "license_source": "https://www.ebi.ac.uk/training/online/courses/biomodels-quick-tour/what-is-biomodels/"},
        "context": {"cell_type": "human Huh7.5 hepatoma", "primary_hepatocyte_parameters_transferred": False,
                    "coupled_to_other_cell_contexts": False, "scope": "Native curated reference-protocol numerical reproduction."},
        "assets": assets, "original_sbml_audit": original, "curated_sbml_audit": curated,
        "protocol": protocol,
        "unit_convention": {"time_coordinate": "hour (3600 seconds)",
            "declared_substance": "nanomole", "declared_volume": "litre", "declared_compartment_size": 1,
            "declared_concentration": "nanomole/litre (nM), retained as source annotation",
            "curator_discrete_operational_mapping": [{"source_coordinate": x, "experimental_label_pM": y} for x, y in experimental_labels.items()],
            "continuous_physical_dose_conversion_established": False,
            "conflict": "Native IFN coordinate 50000 is operationally labeled 1400 pM by the curator, inconsistent with literal exported nM units. Other species include differently scaled protein/mRNA coordinates; no global molecule-count or SI reinterpretation is applied."},
        "loader": {"normalization": "Decode UTF-8 with optional BOM removal only; no XML equation/state/parameter edits.",
                   "journal_input_has_utf8_bom": (args.artifacts / "Model_EV1.xml").read_bytes().startswith(b"\xef\xbb\xbf")},
        "initial_states_original_and_curated_equal": True,
        "conditions": conditions, "original_curated_full_state_comparison": variant_comparison,
        "zero_input_control": zero_control, "trajectory": file_record(trajectory),
        "solver_interpretation": "Actual engine is libRoadRunner CVODE. Source COPASI absolute tolerance adjustment factor 1e-12 is retained as protocol metadata, not equated with a CVODE scalar absolute tolerance.",
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in ["libroadrunner", "python-libsbml", "numpy"]}},
        "reproduction": {"argv": sys.argv, "cwd": str(Path.cwd()), "project_bytes_before": project_bytes},
        "runtime_seconds": time.perf_counter() - started,
        "biological_validation": {"independent_experimental_reproduction_performed": False,
                                  "unit_consistency_or_physical_dose_calibration_claimed": False},
    }
    report["artifact_bytes"] = sum(path.stat().st_size for path in args.artifacts.rglob("*") if path.is_file())
    if report["artifact_bytes"] > 15 * 1024 ** 2:
        raise RuntimeError("Interferon module artifact budget exceeded.")
    report["passed"] = bool(all(item["full_state_convergence"]["passed"] for item in conditions) and
                            variant_comparison["passed"] and zero_control["passed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "conditions": [{"source_ifn": item["ifn_initial_source_coordinate"],
        "curator_label_pM": item["curator_experimental_label_pM"], "ISGF3n": item["summary"]["ISGF3n"],
        "state_convergence_passed": item["full_state_convergence"]["passed"]} for item in conditions],
        "variant_comparison_passed": variant_comparison["passed"], "zero_input_passed": zero_control["passed"],
        "artifact_bytes": report["artifact_bytes"], "output": str(args.output)}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
