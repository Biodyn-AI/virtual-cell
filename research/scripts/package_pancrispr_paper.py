"""Create the submission review package and its manifest from the completed frozen experiments."""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
import zipfile

import numpy as np

from organoid_trplet import digest


def analysis_code(repo):
    """Include the local source dependency closure of the published study programs."""
    scripts = repo / "scripts"
    todo = set(scripts.glob("*pancrispr*.py")) | set(
        scripts.glob("fresh_organoid_sanger*.py")
    )
    found = set()
    while todo:
        path = todo.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module] if isinstance(node, ast.ImportFrom) else []
            )
            for module in filter(None, modules):
                other = scripts / (module.split(".")[0] + ".py")
                if other.exists() and other not in found:
                    todo.add(other)
    return found


def linked_materials(repo, manuscript):
    """Preserve relative source links in the editable paper and its evidence files."""
    pending = [manuscript]
    included = set()
    while pending:
        path = pending.pop()
        if path in included:
            continue
        included.add(path)
        if path.suffix == ".md":
            for ref in re.findall(r"\]\(([^ )]+)\)", path.read_text()):
                if "://" in ref or ref.startswith("#"):
                    continue
                target = (path.parent / ref.split("#")[0]).resolve()
                if (
                    target.is_relative_to(repo)
                    and target.is_file()
                    and target not in included
                ):
                    pending.append(target)
    return included


def make(root, repo, output):
    studies = root / "analyses"
    expected = {}
    members = {
        "manuscript.pdf": repo / "output/pdf/pancrispr_landmark_manuscript.pdf",
        "reproduce.py": repo / "scripts/reproduce_pancrispr_paper.py",
        "figure1.pdf": repo / "results/figures/pancrispr_landmark_replication.pdf",
        "symmetric/forecasts.npz": studies
        / "2026-12-05-pancrispr-symmetric/symmetric_forecasts.npz",
    }
    all_source = json.loads(
        (studies / "2026-12-05-pancrispr-symmetric/scores.json").read_text()
    )["comparisons"]
    for cohort in ("landmark", "second", "reserve"):
        name = "2026-12-05-pancrispr-" + cohort
        folder = studies / name
        members[cohort + "/held.npz"] = folder / "held.npz"
        members[cohort + "/held_receipt.json"] = folder / "held_receipt.json"
        scores = json.loads((folder / "scores.json").read_text())
        if cohort == "reserve":
            lock = json.loads((folder / "joint_seal.json").read_text())
            members[cohort + "/forecasts.npz"] = root / lock["sources"][0]
            members[cohort + "/inputs.npz"] = folder / "inputs.npz"
            members[cohort + "/joint_seal.json"] = folder / "joint_seal.json"
            record = scores["groups"]["primary"]
            means = {n: v["mae"] for n, v in record["metrics"].items()}
            donors = record["patients"]
            measured = record["measured"]
        else:
            members[cohort + "/forecasts.npz"] = folder / "global_forecasts.npz"
            members[cohort + "/global_seal.json"] = folder / "global_seal.json"
            means = {n: v["mae"] for n, v in scores["methods"].items()}
            means["symmetric_unrestricted_fitted"] = all_source[name]["mean_mae"][
                "symmetric_unrestricted_fitted"
            ]
            donors = len(scores["patients"])
            measured = scores["measured"]
        reported = (
            "project",
            "refit_published_RF",
            "control_fitted",
            "control_pooled",
            "symmetric_unrestricted_fitted",
        )
        expected[cohort] = dict(
            donors=donors, measured=measured, mae={n: means[n] for n in reported}
        )
        members[cohort + "/scores.json"] = folder / "scores.json"
    members["symmetric/scores.json"] = (
        studies / "2026-12-05-pancrispr-symmetric/scores.json"
    )
    members["physical/scores.json.gz"] = (
        repo / "results/pancrispr_physical_scores.json.gz"
    )
    members["figure2.pdf"] = repo / "results/figures/pancrispr_source_contributions.pdf"
    members["figure4.pdf"] = repo / "results/figures/pancrispr_generalization.pdf"
    members["figure3.pdf"] = repo / "results/figures/pancrispr_paired_libraries.pdf"
    for source in linked_materials(
        repo, repo / "docs/PANCRISPR_LANDMARK_MANUSCRIPT.md"
    ):
        members["paper-source/" + str(source.relative_to(repo))] = source
    members["predictors/broad_numpy.tar.gz"] = (
        studies
        / "2026-12-05-pancrispr-landmark/portable-library/l200_library_predictor.tar.gz"
    )
    members["predictors/broad_all_sources.tar.gz"] = (
        studies / "2026-12-05-pancrispr-symmetric/all_source_predictor.tar.gz"
    )
    members["predictors/sanger_numpy.tar.gz"] = (
        studies / "2026-12-05-fresh-sanger-ky/portable/sanger_landmark_predictor.tar.gz"
    )
    members["predictors/sanger_verification.json"] = (
        studies / "2026-12-05-fresh-sanger-ky/portable/verification.json"
    )
    members["predictors/sanger_linux_verification.json"] = (
        studies / "2026-12-05-fresh-sanger-ky/portable/linux_replay.json"
    )
    for path in analysis_code(repo):
        members["software/scripts/" + path.name] = path
    for pattern in (
        "pancrispr*.md",
        "fresh_organoid_sanger*.md",
        "predict_pancrispr*.md",
        "predict_fresh_sanger*.md",
    ):
        for path in (repo / "docs").glob(pattern):
            members["protocols/" + path.name] = path
    for prefix, stem, panels in (
        ("sanger", "ky", ("primary", "native", "wide")),
        ("sanger_to_broad", "avana", ("primary", "native")),
    ):
        folder = studies / ("2026-12-05-fresh-sanger-" + stem)
        members[prefix + "/held.npz"] = folder / "held.npz"
        for name in ("forecast_seal.json", "independent_replay.json"):
            members[prefix + "/" + name] = folder / name
        for panel in panels:
            key = prefix + "/" + panel
            members[key + "/forecasts.npz"] = folder / ("forecast_" + panel + ".npz")
            scores_file = folder / ("scores_" + panel + ".json")
            members[key + "/scores.json"] = scores_file
            record = json.loads(scores_file.read_text())
            expected[key] = dict(
                donors=len(record["donors"]),
                measured=record["measured_entries"],
                mae={n: v["mae"] for n, v in record["methods"].items()},
            )
    folder = studies / "2026-12-05-pancrispr-avana-refit"
    for name in (
        "held.npz",
        "held_receipt.json",
        "joint_seal.json",
        "independent_audit.json",
        "refit_training.json",
        "roster.csv",
        "scores.json",
    ):
        members["avana/" + name] = folder / name
    members["avana/forecasts.npz"] = folder / "review_forecasts.npz"
    record = json.loads((folder / "scores.json").read_text())
    with np.load(folder / "review_forecasts.npz") as selected:
        expected["avana"] = dict(
            donors=record["patients"],
            measured=record["measured"],
            mae={n: record["metrics"][n]["mae"] for n in selected["methods"]},
        )
    members["avana/fixed_contrasts.json"] = folder / "fixed_contrasts.json"
    members["sanger_to_broad/residual_sensitivity.json"] = (
        studies / "2026-12-05-fresh-sanger-avana/residual_sensitivity.json"
    )
    members["sanger_to_broad/physical_screen_agreement.json"] = (
        studies / "2026-12-05-fresh-sanger-avana/physical_screen_agreement.json"
    )
    for prefix, stem in (("sanger", "ky"), ("sanger_to_broad", "avana")):
        kernel = studies / "2026-12-05-pancrispr-sanger-kernel"
        for panel in ("primary", "native"):
            tag = stem + "_" + panel
            key = prefix + "/kernel_" + panel
            members[key + "/forecasts.npz"] = kernel / (tag + ".npz")
            members[key + "/seal.json"] = kernel / (tag + "_seal.json")
            members[key + "/scores.json"] = kernel / (tag + "_scores.json")
            scores = json.loads(members[key + "/scores.json"].read_text())
            with np.load(members[key + "/forecasts.npz"]) as bank:
                expected[key] = dict(
                    donors=scores["patients"],
                    measured=scores["measured"],
                    mae={n: scores["mae"][n] for n in bank["methods"]},
                )
    joint = studies / "2026-12-05-fresh-sanger-joint-kernel"
    for prefix, stem in (("sanger", "ky"), ("sanger_to_broad", "avana")):
        for panel in ("primary", "native"):
            tag = stem + "_" + panel
            key = prefix + "/joint_kernel_" + panel
            members[key + "/forecasts.npz"] = joint / (tag + ".npz")
            members[key + "/seal.json"] = joint / (tag + "_seal.json")
            members[key + "/scores.json"] = joint / (tag + "_scores.json")
            scores = json.loads(members[key + "/scores.json"].read_text())
            with np.load(members[key + "/forecasts.npz"]) as bank:
                expected[key] = dict(
                    donors=scores["patients"],
                    measured=scores["measured"],
                    mae={n: scores["mae"][n] for n in bank["methods"]},
                )
    paired = studies / "2026-12-05-pancrispr-paired-libraries"
    for name in (
        "scores.json",
        "held.npz",
        "roster.csv",
        "joint_seal.json",
        "held_receipt.json",
        "remote_replay.json",
    ):
        members["paired/" + name] = paired / name
    members["paired/forecasts.npz"] = paired / "clean_refit/paired_forecasts.npz"
    scores = json.loads((paired / "scores.json").read_text())
    pair_stats = scores["analyses"]["mae"]["all"]
    expected["paired"] = dict(
        donors=len(scores["patients"]),
        measured=2 * sum(scores["matched_counts"]),
        interaction=pair_stats["interaction"]["mean"],
        ci95=pair_stats["interaction"]["ci95"],
        mae={
            k + "|" + n: v
            for k, methods in pair_stats["libraries"].items()
            for n, v in methods["ranked"].items()
        },
    )
    members["sanger_to_broad/paired_order.json"] = (
        repo / "results/pancrispr_matched_lab_order.json"
    )
    members["sanger/19q3_identity.json.gz"] = (
        repo / "results/pancrispr_sanger_19q3_provenance.json.gz"
    )
    members["predictors/broad_27_libraries.tar.gz"] = (
        paired / "paired_library_predictor.tar.gz"
    )
    members["predictors/broad_27_verification.json"] = (
        paired / "portable_verification.json"
    )
    members["predictors/sanger_joint_kernel.tar.gz"] = (
        joint / "portable/sanger_joint_kernel_predictor.tar.gz"
    )
    members["predictors/sanger_joint_replay.json"] = (
        joint / "verification/full_replay.json"
    )
    members["sanger/joint_separate_fit_replay.json"] = (
        joint / "separate_fit_replay.json"
    )
    members["paired/coverage_sensitivity.json"] = paired / "coverage_sensitivity.json"
    members["paired/delta_attribution.json"] = paired / "delta_attribution.json"
    members["predictors/sanger_joint_subset_checks.json"] = (
        joint / "verification/mac_fixed_plus_remote_cli.json"
    )
    members["README.txt"] = repo / "docs/pancrispr_publication_review.txt"
    content = {
        "expected.json": (json.dumps(expected, indent=2) + "\n").encode(),
    }
    manifest = {k: digest(v) for k, v in members.items()}
    manifest.update({k: hashlib.sha256(v).hexdigest() for k, v in content.items()})
    output.parent.mkdir(exist_ok=True, parents=True)
    temporary = output.with_suffix(".partial")
    with zipfile.ZipFile(
        temporary,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=2,
        allowZip64=True,
    ) as archive:
        for key, path in members.items():
            archive.write(
                path,
                key,
                compress_type=(
                    zipfile.ZIP_STORED if key.endswith(".npz") else zipfile.ZIP_DEFLATED
                ),
            )
        for key, value in content.items():
            archive.writestr(key, value)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output)
    print(
        json.dumps(
            dict(
                bytes=output.stat().st_size,
                sha256=digest(output),
                files=len(manifest) + 1,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make(args.root, Path(__file__).resolve().parents[1], args.output)
