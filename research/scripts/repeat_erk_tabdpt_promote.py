"""Verify acquisition-matched ERK TabDPT inputs and issue the official part without replacing prior forecasts."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from repeat_erk_tabdpt_resident import design, sha


def read(path):
    return json.loads(path.read_text())


def promote_file(staged, canonical):
    canonical.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=canonical.parent, suffix=".partial"
    ) as temporary:
        with staged.open("rb") as original:
            shutil.copyfileobj(original, temporary)
        temporary.flush()
        try:
            os.link(temporary.name, canonical)
            writer = "native_cuda"
        except FileExistsError:
            writer = "existing"
    with (
        np.load(staged, allow_pickle=False) as same,
        np.load(canonical, allow_pickle=False) as first,
    ):
        for key in ("ids", "train_ids", "names"):
            if not np.array_equal(same[key], first[key]):
                raise ValueError(
                    f"Original receiving roster or output names differ for {key}"
                )
        if (
            same["values"].shape != first["values"].shape
            or not np.isfinite(first["values"]).all()
            or not np.isfinite(same["values"]).all()
        ):
            raise ValueError("Different receiving output shape or finite coverage")
        difference = np.abs(same["values"] - first["values"])
        maximum = float(difference.max())
        if maximum > 0.0001:
            raise ValueError(
                f"Existing forecast exceeds registered numerical tolerance: {maximum}"
            )
        return {
            "first_writer": writer,
            "canonical_sha256": sha(canonical),
            "staged_sha256": sha(staged),
            "max_abs_difference": maximum,
            "mean_abs_difference": float(difference.mean()),
            "max_by_output": dict(
                zip(
                    same["names"].tolist(), difference.max(axis=0).tolist(), strict=True
                )
            ),
        }


def bind_inputs(analyses, stage, family, group):
    reference = stage / "canonical_validation"
    reference.mkdir(exist_ok=True)
    # Rebuild from every signed raw calibration/held predictor file using the original study functions.
    if not (reference / "masked_design_receipt.json").is_file():
        design(analyses, reference, family, group)
    receipt = read(reference / "masked_design_receipt.json")
    if receipt["source_packet_sha256"] != sha(
        reference / "matched_source.npz"
    ) or receipt["masked_event_registry_sha256"] != sha(
        analyses / "2026-12-07-repeat-erk-pulse/events/registry.json"
    ):
        raise ValueError("Original source or independent scientific design changed")
    if any(
        sha(Path(__file__).with_name(k)) != v
        for k, v in receipt["scientific_code_sha256"].items()
    ):
        raise ValueError("Original estimator code changed")
    orig = read(stage / "masked_design_receipt.json")
    if (
        orig["family"] != family
        or orig["matched_group"] != group
        or orig["source_packet_sha256"] != sha(stage / "matched_source.npz")
    ):
        raise ValueError("Different staged source")
    with (
        np.load(reference / "matched_source.npz", allow_pickle=False) as true,
        np.load(stage / "matched_source.npz", allow_pickle=False) as captured,
    ):
        if set(true) != set(captured):
            raise ValueError("Different masked physical input channels")
        for k in true:
            if not np.array_equal(
                true[k],
                captured[k],
                equal_nan=np.issubdtype(true[k].dtype, np.floating),
            ):
                raise ValueError(f"Different raw or normalized inputs in {k}")
        ids, cal = true["ids"], true["train_ids"]
    if len(set(cal)) != len(cal) or len(set(ids)) != len(ids) or set(cal) & set(ids):
        raise ValueError(
            "Nonunique or overlapping calibration and receiving identities"
        )
    return receipt, ids, cal


def cached_validation(analyses, groups):
    if not groups:
        return {}
    root = (
        analyses / "2026-12-07-repeat-tabdpt-gpu/native_bridge/context_cache/validation"
    )
    references = {}
    for block, mode, rows in [(0, "direct", 256), (15, "residual", 160)]:
        physical = root / f"chunk_{block:02d}"
        raw = physical / "raw_parity.json"
        path = physical / "final_distribution_agreement.json"
        proof = read(path)
        if (
            proof["mode"] != mode
            or proof["rows"] != rows
            or not proof["all_eight_contexts_identical"]
            or not proof["passed_all_limits"]
            or proof["raw_receipt"] != sha(raw)
            or not read(raw)["passed_raw_limits"]
        ):
            raise ValueError(
                "Cache lacks verified original raw ensemble and distribution agreement"
            )
        references[mode] = {
            "physical_reference": str(path.relative_to(analyses)),
            "sha256": sha(path),
        }
    return {"cached_groups": groups, "original_reference_receipts": references}


def issue(analyses, stage, family, group, mode):
    design_receipt, ids, cal = bind_inputs(analyses, stage, family, group)
    p = stage / mode
    staged = p / "staged_bank.npz"
    cert = read(p / "scored_contexts.json")
    capture = read(p / "capture.json")
    if (
        cert["source_sha256"] != sha(stage / "matched_source.npz")
        or cert["staged_bank_sha256"] != sha(staged)
        or cert["issues"] != capture["issues"]
        or cert["original_calls"] != 8 * len(capture["issues"])
        or cert["query_rows"] != len(ids)
        or cert["train_rows"] != len(cal)
    ):
        raise ValueError("Different original eight-ensemble source/forecast receipt")
    with np.load(staged, allow_pickle=False) as s:
        if (
            not np.array_equal(s["ids"], ids)
            or not np.array_equal(s["train_ids"], cal)
            or s["names"].tolist() != ["mean", "median"]
        ):
            raise ValueError(
                "Different held order, context order or distribution summaries"
            )
        if s["values"].shape != (len(ids), 2) or not np.isfinite(s["values"]).all():
            raise ValueError("Incomplete original numerical forecast")
    bound = {}
    cached_groups = {}
    for path in sorted(p.glob("group_*.json")):
        if path.name.endswith(".partial"):
            continue
        proof = read(path)
        if (
            proof["output_sha256"] != sha(path.with_suffix(".npz"))
            or proof["source_capture_sha256"] != sha(p / "capture.json")
            or proof["ensembles"] != 8
        ):
            raise ValueError("Changed grouped raw forecasts")
        if proof.get("cached_contexts"):
            if proof["cached_context_source_sha256"] != sha(
                Path(__file__).with_name("repeat_tabdpt_context_cache.py")
            ):
                raise ValueError("Different context reuse implementation")
            cached_groups[path.name] = len(proof["sizes"])
        bound[path.name] = sha(path)
    for n, checksum in enumerate(capture["issues"]):
        if sha(p / f"chunk_{n:02d}.npz") != checksum:
            raise ValueError("Original seeded context differs")
        if n not in cert["reduced_blocks"]:
            path = p / f"logits_{n:02d}.json"
            proof = read(path)
            if proof["input_sha256"] != checksum or proof["output_sha256"] != sha(
                path.with_suffix(".npz")
            ):
                raise ValueError("Changed native full ensemble")
            bound[path.name] = sha(path)
    dest = (
        analyses
        / (
            "2026-12-07-repeat-erk-history"
            if family == 46
            else "2026-12-07-repeat-erk-pulse"
        )
        / "public_parts/tabdpt"
    )
    canonical = dest / "acquisition_dose" / f"{group}_{mode}.npz"
    verification = dest / "provenance/acquisition_dose" / f"{group}_{mode}.json"
    if verification.exists():
        prior = read(verification)
        if prior["canonical_comparison"]["canonical_sha256"] != sha(canonical) or prior[
            "canonical_comparison"
        ]["staged_sha256"] != sha(staged):
            raise ValueError("Canonical or staged part changed since issue")
        return prior
    cache = cached_validation(analyses, cached_groups)
    compared = promote_file(staged, canonical)
    report = {
        "family": family,
        "group": group,
        "mode": mode,
        "calibration": len(cal),
        "receiving": len(ids),
        "seed": 42,
        "ensembles": 8,
        "original_batches": len(capture["issues"]),
        "context_size": min(1536, len(cal)),
        "same_registered_context_and_feature_rows": True,
        "registered_event_manifest": design_receipt["masked_event_registry_sha256"],
        "independent_design_sha256": sha(
            stage / "canonical_validation/masked_design_receipt.json"
        ),
        "context_capture_sha256": sha(p / "capture.json"),
        "all_context_replay_receipt": sha(p / "scored_contexts.json"),
        "signed_raw_forecasts": bound,
        "canonical_comparison": compared,
        "upstream_weight_sha256": "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb",
        "source_stage_relative_to_analyses": str(stage.relative_to(analyses)),
        "actual_backend": "Original published TabDPT preprocessing, context/permutation selection and distribution on the Mac CPU, with verified CUDA cuBLAS and float32 host calculations for the regression network on YCluster GPU3. Existing first-writer files remain authoritative.",
    }
    if cache:
        report["context_reuse"] = cache
        report["actual_backend"] += (
            " The listed groups reused each of eight observed calibration contexts across original receiving batches, after full- and short-batch verification."
        )
    verification.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=verification.parent, suffix=".partial"
    ) as tmp:
        json.dump(report, tmp, indent=2)
        tmp.write("\n")
        tmp.flush()
        try:
            os.link(tmp.name, verification)
        except FileExistsError:
            stored = read(verification)
            if (
                stored["canonical_comparison"]["canonical_sha256"]
                != compared["canonical_sha256"]
            ):
                raise ValueError("Concurrent release disagrees")
            return stored
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("analyses", type=Path)
    parser.add_argument("family", type=int, choices=[41, 46])
    parser.add_argument("group")
    parser.add_argument("mode", choices=["direct", "residual"])
    args = parser.parse_args()
    print(
        json.dumps(
            issue(args.analyses, args.stage, args.family, args.group, args.mode),
            indent=2,
        )
    )
