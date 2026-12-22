"""Bundle the exact scoring and prediction sources and recheck the published model weights."""

import argparse
import ast
import json
import shutil
from pathlib import Path
from repeat_dense_growth_seal import digest, save_json


def freeze(stage, source, repo):
    scripts = repo / "scripts"
    snapshot = stage / "frozen_code"
    snapshot.mkdir(exist_ok=True)
    queue = [
        scripts / name
        for name in (
            "repeat_dense_growth_provenance.py",
            "repeat_dense_growth_seal.py",
            "repeat_dense_growth_score.py",
            "repeat_dense_growth_fit.py",
            "repeat_dense_growth_run.py",
            "repeat_dense_growth_external.py",
            "repeat_dense_growth_trajectory.py",
            "repeat_dense_growth_ablate.py",
            "repeat_dense_growth_local_ablation.py",
            "predict_dense_nuclear_growth.py",
            "repeat_dense_growth_portable_review.py",
            "repeat_growth_early_slowdown_development.py",
            "repeat_dense_growth_gate.py",
        )
    ]
    copied = {}
    while queue:
        path = queue.pop()
        if path.name in copied:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom)
                else (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
            )
            for module in filter(None, modules):
                dep = scripts / (module.split(".")[0] + ".py")
                if dep.exists() and dep.name not in copied:
                    queue.append(dep)
        target = snapshot / path.name
        shutil.copyfile(path, target)
        copied[path.name] = digest(target)
    plan = stage / "frozen_plan.md"
    shutil.copyfile(repo / "docs/repeat_dense_growth_plan.md", plan)
    archive = stage.parent
    prior = archive / "2026-12-07-repeat-mcf10a-multicenter/model_provenance.json"
    previous = json.loads(prior.read_text())["external_files_relative_to_analyses"]
    expected = {
        p: h
        for p, h in previous.items()
        if any(
            k in p
            for k in (
                "regressor.pt",
                "regressor-v2",
                "weights.json",
                "tabdpt1_3",
                "Kumo-Tabular_manifest",
                "weights.sha256",
            )
        )
    }
    seq = archive / "2026-12-07-repeat-drug-dynamics"
    seq_manifest = json.loads((seq / "chronos_primary_seal.json").read_text())
    for name, value in seq_manifest["parts"].items():
        if name.startswith(("chronos2/", "chronos3/")):
            expected[str((seq / name).relative_to(archive))] = value
    checked = {}
    for key, value in sorted(expected.items()):
        actual = digest(archive / key)
        if actual != value:
            raise ValueError(f"Original public model or manifest changed: {key}")
        checked[key] = actual
    recorded = [
        seq / "chronos2/executed_runtime.json",
        archive / "2026-12-07-repeat-motion/repro/cache_complete.json",
        archive
        / "2026-12-07-repeat-drug-aml-followup/public_models/structured-data-models_git.json",
    ]
    extra = {str(f.relative_to(archive)): digest(f) for f in recorded}
    info = {
        "code": dict(sorted(copied.items())),
        "external_files_relative_to_analyses": checked,
        "sources_and_runtime": extra,
        "source": digest(source / "frozen_source_registry.json"),
        "frozen_plan": digest(plan),
        "development_selection": digest(stage / "nomination.json"),
        "nominee_formula": "0.75 * mean(shared-capacity peer logistic, condition-shrunk treatment transient) + 0.125 * (full-historical residual TabICL median + local-and-historical direct landmark TabICL median). Training selected this single recipe from ten candidates. All receiving landmark labels finish by 48 hours.",
        "counts": "Forecasts are log2((count72+1)/(count48+1)). Every method has the same physical lower bound at zero predicted nuclei.",
        "source_exclusions": "The historical trainee excludes Vanderbilt HTS001, HTS007 and HTS031; each receiving laboratory uses its own early measurements only.",
        "numerical_runtime": "Complete classical and numerical folds ran on ihor1, official tabular/time-model inference used the USB archived CPU environments.",
    }
    save_json(stage / "model_provenance.json", info)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = cli.parse_args()
    print(len(freeze(args.stage, args.source, args.repo)["code"]), "archived sources")
