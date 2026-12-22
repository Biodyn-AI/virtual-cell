"""Archive native respiration sources, chronology, code and weights for the two-site comparison."""

import argparse
import json
import shutil
from pathlib import Path
from repeat_dry_mass_provenance import snapshot
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha
from repeat_fibroblast_respiration_fit import TASKS
from repeat_fibroblast_respiration_model import SITES


def make(root, repo):
    original = json.loads(
        (
            root.parent / "2026-12-07-repeat-dense-growth/model_provenance.json"
        ).read_text()
    )
    refs = {
        **original["external_files_relative_to_analyses"],
        **original["sources_and_runtime"],
    }
    used = {k: v for k, v in refs.items() if "chronos" not in k.casefold()}
    for k, v in used.items():
        if sha(root.parent / k) != v:
            raise ValueError("Archived public-model dependency differs: " + k)
    names = [
        f"repeat_fibroblast_respiration_{part}.py"
        for part in (
            "acquire",
            "columbia",
            "data",
            "domain",
            "fit",
            "independent",
            "injection",
            "model",
            "provenance",
            "score",
        )
    ]
    files = snapshot(root, repo / "scripts", names)
    files.extend((root / "repro/primary_before_third_site").glob("*.py"))
    dest = root / "repro/issuing_code/repeat_fibroblast_respiration_domain.R"
    rcode = repo / "scripts" / dest.name
    if dest.exists() and sha(dest) != sha(rcode):
        raise ValueError("Original R invocation changed")
    if not dest.exists():
        shutil.copyfile(rcode, dest)
    files.extend(
        [
            dest,
            root / "frozen_model_plan.md",
            root / "frozen_source_plan.md",
            root / "source_scope.md",
            root / "registered_domain_comparison.md",
        ]
    )
    for ext in ("*.py", "*.R", "*.md"):
        files.extend((root / "repro").glob(ext))
    files.extend((root / "repro/R_packages").glob("*.tgz"))
    files.extend(p for p in (root / "source").rglob("*") if p.is_file())
    for site in SITES:
        files.extend(
            root / site / n
            for n in (
                "domain_fit_audit.json",
                "domain_native_fits.csv",
                "source_registry.json",
                "calibration_cycles.csv",
                "early.csv",
                "calibration.csv",
            )
        )
        files.extend(
            root / "models" / (site + "_" + k + ".npz")
            for k in ("features", "domain", *TASKS)
        )
    files.append(root / "Columbia/exposed_calibration_dates.json")
    if (root / "Columbia/injection_metadata.json").exists():
        files.append(root / "Columbia/injection_metadata.json")
    files.extend((root / "Columbia").glob("native_wave_early_review.json"))
    hashes = {str(p.relative_to(root)): sha(p) for p in sorted(set(files))}
    immutable(
        root / "model_provenance.json",
        {"local_files": hashes, "external_files_relative_to_analyses": used},
    )
    return len(hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    a = p.parse_args()
    print(make(a.root, a.repo))
