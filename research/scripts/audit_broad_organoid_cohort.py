"""Audit Broad dome-screen eligibility using only identifiers and release annotations."""

import argparse
import csv
import json
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def table(columns, key):
    """Breadbox serializes each metadata column as a mapping from its row identifier."""
    keys = columns[key]
    if any(column.keys() != keys.keys() for column in columns.values()):
        raise ValueError(f"Inconsistent identifiers in {key} table")
    return {i: {k: v[i] for k, v in columns.items()} for i in keys}


def annotate_screens(screens, conditions, models, expression, released):
    rows = []
    for sid, screen in screens.items():
        mid = screen["ModelID"]
        condition = conditions[screen["ModelConditionID"]]
        if condition["ModelID"] != mid:
            raise ValueError(
                f"Screen {sid} has contradictory model and condition assignments"
            )
        model = models[mid]
        row = dict(
            screen, CellFormat=condition["CellFormat"], HasBasalRNA=mid in expression
        )
        for key in ("ModelType", "GrowthPattern", "PatientID", "OncotreeLineage"):
            row[key] = model[key]
        row["Released"] = sid in released
        row["EligibleDome"] = all(
            (
                row["Released"],
                row["PassesQC"] == "True",
                row["CanInclude"] == "True",
                row["ScreenType"] == "3DO",
                row["CellFormat"] == "dome",
                row["ModelType"] == "Organoid",
                row["GrowthPattern"] == "Dome",
                row["HasBasalRNA"],
            )
        )
        rows.append(row)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit_other_sources(root, source, models, fresh, calibration, destination):
    """Match donor identifiers across releases and across Sanger and Broad namespaces."""
    with np.load(root / "analyses/2026-11-30-organoid-assay/priors.npz") as priors:
        source_lines = set(priors["line_ids"])
    line_donors = {models[mid]["PatientID"] for mid in source_lines if mid in models}
    with np.load(root / "analyses/2026-11-30-organoid-fitness/org_inputs.npz") as org:
        sanger_donors = set(org["patient"][~org["held"]])
        n_sanger_source = int((~org["held"]).sum())
    aliases = read_json(source / "model_alias_metadata.json")
    modern_ids = defaultdict(set)
    for field in ("SangerModelID", "RRID", "HCMIID"):
        for mid, alias in aliases[field].items():
            if alias:
                modern_ids[field, alias].add(mid)
    with zipfile.ZipFile(
        root / "source-archives/organoid-fitness-published/validation.zip"
    ) as archive:
        registry = next(
            x
            for x in archive.namelist()
            if x.endswith("sanger_independent_cohort_excluded_14.csv")
        )
        overlap = list(csv.DictReader(io.StringIO(archive.read(registry).decode())))
    for r in overlap:
        if r["broad_model_id"] in models:
            for field in ("sample_ID", "sanger_ID"):
                if r[field]:
                    modern_ids["published_name", r[field]].add(r["broad_model_id"])
    donors = defaultdict(set)
    with (root / "analyses/2026-11-30-fitness-transfer/models.csv").open() as stream:
        for r in csv.DictReader(stream):
            matched = {r["BROAD_ID"]} if r["BROAD_ID"] in models else set()
            for sanger_key, broad_key in (
                ("model_id", "SangerModelID"),
                ("RRID", "RRID"),
                ("HCMI", "HCMIID"),
                ("model_name", "HCMIID"),
                ("model_name", "published_name"),
                ("HCMI", "published_name"),
            ):
                if r[sanger_key]:
                    matched.update(modern_ids[broad_key, r[sanger_key]])
            if r["patient_id"]:
                donors[r["patient_id"]].update(
                    models[m]["PatientID"] for m in matched if models[m]["PatientID"]
                )
    # Include unmapped catalog donors explicitly so a missing cross-site alias is visible.
    write_csv(
        destination / "sanger_passport_to_current_broad_patient.csv",
        [
            {"SangerPatientID": patient, "PatientID": broad}
            for patient, linked in sorted(donors.items())
            for broad in sorted(linked) or [""]
        ],
    )
    mapped = set().union(*(donors[p] for p in sanger_donors))
    return dict(
        project_source_lines=len(source_lines),
        project_unresolved_lines=sorted(
            mid
            for mid in source_lines
            if mid not in models or not models[mid]["PatientID"]
        ),
        project_source_donors=len(line_donors),
        project_fresh_donor_overlap=sorted(line_donors & fresh),
        project_calibration_donor_overlap=sorted(line_donors & calibration),
        sanger_source_models=n_sanger_source,
        sanger_source_donors=len(sanger_donors),
        sanger_source_donors_with_identified_broad_link=sum(
            bool(donors[p]) for p in sanger_donors
        ),
        sanger_fresh_donor_overlap_identified=sorted(mapped & fresh),
        sanger_calibration_donor_overlap_identified=sorted(mapped & calibration),
        sanger_public_registry_donor_count_with_fresh_donor=sum(
            bool(v & fresh) for v in donors.values()
        ),
        sanger_public_registry_fresh_correspondence={
            p: sorted(v & fresh) for p, v in donors.items() if v & fresh
        },
    )


def audit(root, destination):
    sources = root / "source-archives"
    source = sources / "2026-12-05-broad-organoid-cohort-metadata"
    original = sources / "2026-12-05-broad-nextgen-index"
    release = {
        x["given_id"]: {"uuid": x["id"], "version": x["taiga_id"]}
        for x in read_json(source / "datasets.json")
        if x["given_id"]
        in {
            "screen_metadata",
            "modelcondition_metadata",
            "depmap_model_metadata",
            "expression",
        }
    }
    models = table(read_json(source / "depmap_model_metadata.json"), "ModelID")
    conditions = table(
        read_json(source / "modelcondition_metadata.json"), "ModelConditionID"
    )
    screens = table(read_json(source / "screen_metadata.json"), "ScreenID")
    expression = {r["id"] for r in read_json(source / "expression-models.json")}
    released = {r["id"] for r in read_json(original / "screen-samples.json")}
    assert released == {
        sid
        for sid, r in screens.items()
        if r["PassesQC"] == "True" and r["CanInclude"] == "True"
    }
    rows = annotate_screens(screens, conditions, models, expression, released)
    with (original / "author_screen_metadata.csv").open() as stream:
        original_screens = {r["ScreenID"] for r in csv.DictReader(stream)}
    paper = {
        r["ScreenID"]: r for r in read_json(original / "manuscript_94_screens.json")
    }
    ref = read_json(original / "manuscript_433_control_screens.json")
    with np.load(root / "analyses/2026-11-30-organoid-published/bridge.npz") as bridge:
        panel = set(bridge["br_ids"])
    with np.load(root / "analyses/2026-12-05-organoid-trplet/train.npz") as arch:
        training = set(arch["lines"])
    training_donors = {
        models[mid]["PatientID"]
        for mid in training
        if mid in models and models[mid]["PatientID"]
    }
    dome = [r for r in rows if r["EligibleDome"]]
    old = set(paper)
    matches = {r["ScreenID"] for r in dome}
    grouped = defaultdict(lambda: defaultdict(list))
    crosswalk = []
    for r in sorted(dome, key=lambda x: x["ScreenID"]):
        sid, new = r["ScreenID"], r["ModelID"]
        if sid not in paper:
            continue
        mid = paper[sid]["ModelID"]
        status = "outside84"
        if mid in panel:
            status = (
                "previously_measured_40"
                if mid in training
                else "previously_unexposed_44"
            )
        grouped[status][r["PatientID"]].append(mid)
        out = {
            "ScreenID": sid,
            "ManuscriptModelID": mid,
            "ManuscriptConditionID": paper[sid]["ModelConditionID"],
        }
        for key in (
            "ModelID",
            "ModelConditionID",
            "ScreenType",
            "PassesQC",
            "CanInclude",
            "CellFormat",
            "PatientID",
            "OncotreeLineage",
            "GrowthPattern",
            "ModelType",
        ):
            out[key] = r[key]
        out.update(
            CellLineName=models[new]["CellLineName"],
            HCMIID=models[new]["HCMIID"],
            HasBasalRNA=r["HasBasalRNA"],
            ModelIDChanged=mid != new,
            ConditionIDChanged=r["ModelConditionID"] != out["ManuscriptConditionID"],
            HistoricalPanel=status,
        )
        crosswalk.append(out)
    organoids = {
        mid
        for mid, r in models.items()
        if r["GrowthPattern"] == "Dome" and r["ModelType"] == "Organoid"
    }
    available = [r for r in rows if r["Released"]]
    other = [
        r for r in available if r["ModelID"] in organoids and not r["EligibleDome"]
    ]
    unseen = organoids - {r["ModelID"] for r in available}
    new_screens = [r for r in available if r["ScreenID"] not in original_screens]
    excluded = [
        {
            "ModelID": m,
            "PatientID": models[m]["PatientID"],
            "OncotreeLineage": models[m]["OncotreeLineage"],
            "HasBasalRNA": m in expression,
        }
        for m in sorted(unseen)
    ]
    fresh, calibration = (
        grouped["previously_unexposed_44"],
        grouped["previously_measured_40"],
    )
    paper_donors = {r["PatientID"] for r in crosswalk}
    missing_train = sorted(
        mid for mid in training if mid not in models or not models[mid]["PatientID"]
    )
    with (source / "23q2-Model.csv").open() as stream:
        historical = {r["ModelID"]: r["PatientID"] for r in csv.DictReader(stream)}
    summary = dict(
        release=release,
        n_screens=len(screens),
        n_conditions=len(conditions),
        n_models=len(models),
        n_rna_models=len(expression),
        released_qc_pass=len(released),
        paper_dome=len(old),
        eligible_dome=len(dome),
        original_missing=sorted(old - matches),
        additional_screen_ids=sorted(matches - old),
        matched_patient_ids=len(paper_donors),
        additional_patient_ids=sorted(
            {r["PatientID"] for r in dome if r["ScreenID"] not in old} - paper_donors
        ),
        missing_patient_ids=sum(not r["PatientID"] for r in crosswalk),
        dome_tissue_lineages=Counter(r["OncotreeLineage"] for r in dome),
        original_tissue_origin_present=sum(
            bool(models[r["ModelID"]]["TissueOrigin"]) for r in crosswalk
        ),
        current_changed_model=[r for r in crosswalk if r["ModelIDChanged"]],
        current_changed_condition=[
            r["ScreenID"] for r in crosswalk if r["ConditionIDChanged"]
        ],
        manuscript_controls=len(ref),
        manuscript_unique_control_models=len({r["ModelID"] for r in ref}),
        control_id_mismatches=[
            r["ScreenID"]
            for r in ref
            if r["ScreenID"] not in released
            or any(
                r[k] != screens[r["ScreenID"]][k]
                for k in ("ModelID", "ModelConditionID")
            )
        ],
        organoid_dome_models=len(organoids),
        organoid_dome_models_with_rna=len(organoids & expression),
        organoid_models_without_released_screen=len(unseen),
        unscreened_organoids_with_rna=len(unseen & expression),
        other_screen_types=Counter(r["ScreenType"] for r in other),
        other_screen_formats=Counter(r["CellFormat"] for r in other),
        other_screen_donors=len({r["PatientID"] for r in other}),
        other_screen_rna=sum(r["HasBasalRNA"] for r in other),
        other_represented_donors=sorted({r["PatientID"] for r in other} & paper_donors),
        new_since_manuscript=len(new_screens),
        new_screen_types=Counter(r["ScreenType"] for r in new_screens),
        modeled_screens=sum(r["ManuscriptModelID"] in panel for r in crosswalk),
        calibration_donors=len(calibration),
        fresh_donors=len(fresh),
        calibration_and_fresh_shared_donors=sorted(set(fresh) & set(calibration)),
        calibration_repeated_donors={
            p: sorted(ids) for p, ids in calibration.items() if len(ids) > 1
        },
        historical_source_lines=len(training),
        mapped_historical_source_lines=len(training) - len(missing_train),
        mapped_historical_source_donors=len(training_donors),
        unmapped_historical_source_lines=missing_train,
        unmapped_source_donor_in_official_23q2={
            mid: historical.get(mid) for mid in missing_train
        },
        fresh_donors_in_mapped_historical_source=sorted(set(fresh) & training_donors),
    )
    destination.mkdir(parents=True, exist_ok=True)
    summary["source_donor_overlap_checks"] = audit_other_sources(
        root, source, models, set(fresh), set(calibration), destination
    )
    for name, collection in [
        ("broad_organoid_26q3_crosswalk", crosswalk),
        ("other_organoid_screens", other),
        ("organoid_models_without_released_screen", excluded),
        ("newly_released_screens", new_screens),
    ]:
        write_csv(destination / (name + ".csv"), collection)
    (destination / "broad_organoid_26q3_cohort_audit.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    audit(args.archive_root, args.destination)
