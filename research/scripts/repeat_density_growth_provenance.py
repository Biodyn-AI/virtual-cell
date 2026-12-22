"""Freeze density-study code and the previously fixed historical training dependencies."""

import argparse
import ast
import json
from pathlib import Path

from repeat_density_growth_source import digest, save


def freeze(stage, historical, repository):
    root = repository / "scripts"
    code = stage / "frozen_code"
    code.mkdir(exist_ok=True)
    needed = [
        "repeat_density_growth_source.py",
        "repeat_density_growth_fit.py",
        "repeat_density_growth_remote.py",
        "repeat_density_growth_score.py",
        "repeat_density_growth_provenance.py",
        "repeat_mcf10a_multicenter_fit.py",
    ]
    copied = {}
    while needed:
        name = needed.pop()
        if name in copied:
            continue
        path = root / name
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            else:
                continue
            for module in filter(None, modules):
                filename = module.split(".")[0] + ".py"
                if (root / filename).is_file() and filename not in copied:
                    needed.append(filename)
        save(code / name, path.read_bytes())
        copied[name] = digest(code / name)
    names = {
        "prior_model_provenance.json": "model_provenance.json",
        "development/historical_training_groups.csv.gz": "development/groups.csv.gz",
        "development/filtered_f20_archive.csv.gz": "development/filtered_f20_archive.csv.gz",
    }
    local = {}
    for target, original in names.items():
        save(stage / target, (historical / original).read_bytes())
        local[target] = digest(stage / target)
    local["source/austin/author_code.json"] = digest(
        stage / "source/austin/author_code.json"
    )
    for whl in (stage / "source/runtime").glob("*.whl"):
        local[str(whl.relative_to(stage))] = digest(whl)
    record = {
        "original_prior_trial": historical.name,
        "frozen_sources": copied,
        "historical_inputs": local,
        "public_model_weight_manifests": "prior_model_provenance.json",
        "receiving_training": "Only already observed five-clock prefixes and their embedded 24-to-48h labels.",
    }
    save(
        stage / "historical_dependency.json",
        (json.dumps(record, sort_keys=True, indent=2) + "\n").encode(),
    )
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("historical", type=Path)
    cli.add_argument(
        "--repository", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = cli.parse_args()
    print(
        len(freeze(args.stage, args.historical, args.repository)["frozen_sources"]),
        "closed scripts",
    )
