"""Preserve original instruments, replay code and official public-model revisions."""

import argparse
import ast
import json
import shutil
from pathlib import Path

from repeat_dry_mass_score import digest, immutable


def snapshot(root, source_dir, names):
    dest = root / "repro" / "issuing_code"
    dest.mkdir(exist_ok=True, parents=True)
    pending = list(names)
    seen = set()
    while pending:
        filename = pending.pop()
        if filename in seen:
            continue
        seen.add(filename)
        source = source_dir / filename
        target = dest / filename
        if target.exists() and digest(target) != digest(source):
            raise ValueError(f"Existing issuing code differs: {filename}")
        if not target.exists():
            shutil.copyfile(source, target)
        for node in ast.walk(ast.parse(source.read_bytes())):
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom)
                else (
                    [n.name for n in node.names] if isinstance(node, ast.Import) else []
                )
            )
            for name in filter(None, modules):
                other = name.split(".")[0] + ".py"
                if (source_dir / other).is_file() and other not in seen:
                    pending.append(other)
    return [dest / name for name in sorted(seen)]


def manifest(root, source, family, repo):
    archive = root.parent
    competitor = archive / "2026-12-07-repeat-dense-growth/model_provenance.json"
    previous = json.loads(competitor.read_text())
    external = {
        **previous["external_files_relative_to_analyses"],
        **previous["sources_and_runtime"],
    }
    receiving = {"York": source / "York/source_registry.json"}
    if family == 26:
        receiving["Brno"] = root / "brno/source/native_features/registry.json"
        files = [
            root / "brno/source/acquisition_metadata.csv",
            root / "brno/source/feature_extraction_1.m",
            *[
                root / "brno/tables" / (k + s)
                for k in ("early", "calibration")
                for s in (".csv", ".json")
            ],
        ]
    else:
        receiving["Utah"] = source / "Utah/source_registry.json"
        files = [
            source / "Utah/early.csv",
            source / "Utah/calibration.csv",
            source / "source_metadata/Utah2022_physical_registration.json",
            source / "York/backgrounds.csv",
        ]
    if (root / "physical_cutoff.md").exists():
        files.extend(
            [
                source / "York/native_clocks.csv",
                source / f"F{family}_source_cutoff.json",
                source / f"F{family}_chronos_source_cutoff.json",
            ]
        )
        if family == 25:
            files.append(source / "Utah/native_clocks.csv")
    files.extend(receiving.values())
    files.extend(
        source / folder / k
        for folder in ("York", "Harvard_processed")
        for k in ("early.csv", "calibration.csv", "source_registry.json")
    )
    for path in files:
        external[str(path.relative_to(archive))] = digest(path)
    scripts = repo / "scripts"
    names = [
        "repeat_dry_mass" + suffix + ".py"
        for suffix in (
            "",
            "_design",
            "_models",
            "_chronos",
            "_score",
            "_forecast",
            "_gate",
            "_provenance",
        )
    ]
    names += (
        ["repeat_dry_mass_brno_features.py", "repeat_dry_mass_brno.py"]
        if family == 26
        else ["repeat_dry_mass_utah.py"]
    )
    if (root / "physical_cutoff.md").exists():
        names.append("repeat_dry_mass_cutoff_review.py")
    keep = snapshot(root, scripts, names)
    keep.extend(sorted((root / "repro").glob("*.py")))
    if (root / "physical_cutoff.md").exists():
        keep.append(root / "physical_cutoff.md")
        keep.append(root / "chronology_validation.json")
    keep.extend(
        [
            root / "plan.md",
            root
            / (
                "companion_untreated_plan.md"
                if family == 26
                else "companion_treated_plan.md"
            ),
        ]
    )
    m = {
        "family": family,
        "local_files": {str(path.relative_to(root)): digest(path) for path in keep},
        "input_files_relative_to_analyses": dict(sorted(external.items())),
        "receiving_source_registries": {
            k: str(v.relative_to(archive)) for k, v in receiving.items()
        },
        "reference": "Only native early tracks and prospectively permitted calibration outcomes from the two receiving laboratories and processed Harvard calibration tracks enter the predictors.",
    }
    immutable(root / "model_provenance.json", m)
    return m


def cutoff_manifest(root, source, family, repo):
    """Retain the source-clock checks and the exact code that verified the numeric closure."""
    dest = root / "repro" / "closure_code"
    dest.mkdir(parents=True, exist_ok=True)
    names = (
        "repeat_dry_mass_score.py",
        "repeat_dry_mass_cutoff_review.py",
        "repeat_dry_mass_chronological.py",
        "repeat_dry_mass_provenance.py",
    )
    files = []
    for name in names:
        current = repo / "scripts" / name
        target = dest / name
        if target.exists() and digest(target) != digest(current):
            raise ValueError(f"Different closure implementation: {name}")
        if not target.exists():
            shutil.copyfile(current, target)
        files.append(target)
    files.extend(
        [
            root / "physical_cutoff.md",
            root / "chronology_validation.json",
            root / "repro" / "complete_scoring.py",
            source / "York" / "native_clocks.csv",
            source / f"F{family}_source_cutoff.json",
            source / f"F{family}_chronos_source_cutoff.json",
        ]
    )
    if family == 25:
        files.extend(
            [
                source / "Utah" / "native_clocks.csv",
                source / "F25_cutoff_exact_reviewer_diagnosis.json",
            ]
        )
    immutable(
        root / "chronology_provenance.json",
        {
            "model_provenance_sha256": digest(root / "model_provenance.json"),
            "files_relative_to_analyses": {
                str(k.relative_to(root.parent)): digest(k) for k in files
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--family", choices=(25, 26), type=int, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    a = p.parse_args()
    print(
        len(manifest(a.root, a.source, a.family, a.repo)["local_files"]),
        "archived local files",
    )
