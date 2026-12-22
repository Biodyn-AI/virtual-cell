"""Register unexposed project donors from older catalogs and request their landmark values only."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import numpy as np
import pandas as pd
from organoid_adherent_transfer import MATRIX_URL, download
from organoid_trplet import digest
from pancrispr_independent import alias_key
from pancrispr_second import outcome_rows, aliases

STUDY = "2026-12-05-pancrispr-reserve"
AVANA = "2026-12-05-pancrispr-avana-refit"


def linked_models(exposure, metadata):
    """Expand identities transitively, since patient IDs and model aliases can change."""
    exposed = set(exposure)
    while True:
        tokens = set().union(*(metadata.get(k, set()) for k in exposed))
        expanded = exposed | {k for k, values in metadata.items() if tokens & values}
        if expanded == exposed:
            return expanded
        exposed = expanded


def era_metadata(folder):
    folder.mkdir(parents=True, exist_ok=True)
    release = folder / "19q3-release.json"
    if not release.exists():
        with urllib.request.urlopen(
            "https://api.figshare.com/v2/articles/9201770/versions/2", timeout=40
        ) as reply:
            release.write_bytes(reply.read())
    files = {f["name"]: f for f in json.loads(release.read_text())["files"]}
    for name in ("sample_info.csv", "Achilles_replicate_map.csv"):
        path = folder / ("19q3_" + name)
        if not path.exists():
            with urllib.request.urlopen(
                files[name]["download_url"], timeout=60
            ) as reply:
                path.write_bytes(reply.read())
        if hashlib.md5(path.read_bytes()).hexdigest() != files[name]["computed_md5"]:
            raise ValueError("Historical metadata differ from the publisher receipt")


def registry(r, cohort=STUDY):
    study = r / "analyses" / cohort
    folder = r / "source-archives" / STUDY
    study.mkdir(exist_ok=True)
    if (study / "roster_seal.json").exists():
        raise FileExistsError("Cohort already frozen")
    era_metadata(folder)
    s = r / "source-archives"
    a = r / "analyses"
    m = s / "2026-12-05-broad-organoid-cohort-metadata"
    release = s / "2026-12-05-broad-nextgen-index"
    old = s / "organoid-fitness-published"
    P = "2026-12-05-pancrispr-landmark"
    Q = "2026-12-05-pancrispr-second"
    current = pd.DataFrame(json.loads((m / "depmap_model_metadata.json").read_text()))
    sc = pd.DataFrame(json.loads((m / "screen_metadata.json").read_text()))
    mc = pd.DataFrame(json.loads((m / "modelcondition_metadata.json").read_text()))
    x = (
        current.to_dict("records")
        + pd.read_csv(old / "depmap24q4/Model.csv", keep_default_na=False).to_dict(
            "records"
        )
        + pd.read_csv(m / "23q2-Model.csv", keep_default_na=False).to_dict("records")
    )
    expo = outcome_rows(s / P / "19q4_Achilles_gene_effect.csv")
    expo.update(pd.read_csv(folder / "19q3_Achilles_replicate_map.csv").DepMap_ID)
    later = outcome_rows(old / "trplet/CRISPR_DepMap_23Q2_Score_Chronos.csv")
    historic = outcome_rows(old / "depmap24q4/CRISPRGeneEffect.csv")
    screens = set()
    for n in ["manuscript_433_control_screens.json", "manuscript_94_screens.json"]:
        z = json.loads((release / n).read_text())
        expo |= {q["ModelID"] for q in z}
        screens |= {q["ScreenID"] for q in z}
    extra = (
        [a / STUDY / "roster.csv", a / P / "paired_controls_roster.csv"]
        if cohort == AVANA
        else []
    )
    for f in [
        *extra,
        a / P / "roster.csv",
        a / Q / "roster.csv",
        a / "2026-12-05-organoid-adherent-transfer/roster.csv",
        m / "other_organoid_screens.csv",
    ]:
        z = pd.read_csv(f)
        expo |= set(z.ModelID)
        screens |= set(z.ScreenID)
    expo.update(sc.loc[sc.index.intersection(screens)].ModelID)
    with np.load(a / "2026-11-30-organoid-assay/priors.npz") as z:
        if cohort == STUDY:
            expo.update(z["line_ids"])
        sg = set(z["org_patients"])
    with np.load(a / "2026-11-30-organoid-fitness/org_inputs.npz") as z:
        sg.update(z["patient"])
    with np.load(a / "2026-11-30-fitness-transfer/inputs.npz") as z:
        sg.update(z["patients"])
    sanger_res = s / "2026-12-05-fresh-sanger-ky/preliminary_identity_audit.json"
    for row in json.loads(sanger_res.read_text())["remaining"]:
        expo.update(row[3])
        sg.add(row[2])
    dempster = json.loads(
        gzip.decompress(
            (
                Path(__file__).resolve().parents[1]
                / "results/pancrispr_dempster_historical_exposure.json.gz"
            ).read_bytes()
        )
    )
    expo.update(v["model"] for v in dempster["rows"])
    links = pd.read_csv(
        m / "sanger_passport_to_current_broad_patient.csv", keep_default_na=False
    )
    patients = set(
        links.loc[links.SangerPatientID.isin(sg) & links.PatientID.ne(""), "PatientID"]
    )

    expo.update(current[current.PatientID.isin(patients)].index)
    ident = defaultdict(set)
    for record in x + pd.DataFrame(
        json.loads((m / "model_alias_metadata.json").read_text())
    ).to_dict("records"):
        key = record["ModelID"]
        ident[key].update(aliases(record))
        if record.get("PatientID") and pd.notna(record["PatientID"]):
            ident[key].add(("patient", record["PatientID"]))
        token = alias_key("COSMIC", record.get("COSMIC"))
        if token:
            ident[key].add(("COSMIC", token.removesuffix(".0")))
    for path in [folder / "19q3_sample_info.csv", s / Q / "19q4_sample_info.csv"]:
        for v in pd.read_csv(path, keep_default_na=False, dtype=str).to_dict("records"):
            fields = [
                ("name", v["stripped_cell_line_name"]),
                ("name", v.get("CCLE_Name") or v.get("CCLE Name")),
                ("SangerModelID", v["Sanger_model_ID"]),
                ("RRID", v["RRID"]),
                ("COSMIC", v["COSMIC_ID"].removesuffix(".0")),
            ]
            fields.extend(("name", alias) for alias in re.split(r"[;/|,]", v["alias"]))
            for key, val in fields:
                normalized = alias_key("CellLineName" if key == "name" else key, val)
                if normalized:
                    ident[v["DepMap_ID"]].add((key, normalized))
    blocked = linked_models(expo, ident)
    avail = {v["id"] for v in json.loads((release / "screen-samples.json").read_text())}
    q = (
        sc[
            sc.index.isin(avail)
            & (sc.QCStatus == "PASS")
            & (sc.CanInclude == "True")
            & ~sc.ModelID.isin(blocked)
            & ~sc.index.isin(screens)
        ]
        .join(
            current[
                [
                    "PatientID",
                    "ModelType",
                    "EngineeredModel",
                    "OncotreeLineage",
                    "CellLineName",
                ]
            ],
            on="ModelID",
        )
        .join(mc[["CellFormat", "PrescreenTreatmentDrug"]], on="ModelConditionID")
    )
    q = q[q.PatientID.notna()].copy()
    q["used23"] = q.ModelID.isin(later)
    q["historical24"] = q.ModelID.isin(historic)

    eligible = (
        q.Library.isin(["Humagne-CD", "Avana"])
        & q.ModelType.eq("Cell Line")
        & q.PrescreenTreatmentDrug.isna()
        & q.OncotreeLineage.notna()
    )
    if cohort == AVANA:
        with np.load(a / P / "history.npz") as hist:
            historic_patients = set(hist["patients"].tolist())
            historical_lines = set(hist["lines"].tolist())
        eligible &= (
            q.PatientID.isin(historic_patients)
            & q.Library.eq("Avana")
            & q.ScreenType.eq("2DS")
            & q.EngineeredModel.isna()
        )
    roster = q[eligible].sort_index().drop_duplicates("PatientID").copy()
    if cohort == AVANA:
        # Keep one representative even when past releases assigned two patient IDs to a family.
        related_models = set()
        chosen = []
        for screen, model in roster.ModelID.items():
            if model not in related_models:
                chosen.append(screen)
                related_models |= linked_models({model}, ident)
        roster = roster.loc[chosen]
        relatives = linked_models(set(roster.ModelID), ident)
        excluded = historic_patients & (
            set(current.reindex(list(relatives)).PatientID.dropna())
            | set(roster.PatientID)
        )
        excluded |= historic_patients & {
            v for model in relatives for k, v in ident[model] if k == "patient"
        }
        training = historic_patients - excluded
        if not set(roster.PatientID) <= excluded or not training:
            raise ValueError("Invalid donor exclusion")
        refit = dict(
            historical_excluded_patients=sorted(excluded),
            training_patients=sorted(training),
            excluded_models=sorted(relatives),
            historical_excluded_lines=sorted(historical_lines & relatives),
        )
        (study / "refit_training.json").write_text(json.dumps(refit, indent=2) + "\n")
    roster["primary"] = roster.EngineeredModel.isna()
    if roster.primary.sum() < 5:
        raise ValueError("Insufficient eligible donors")
    dest = study / "roster.csv"
    roster.to_csv(dest, index=False)
    primary = roster[roster.primary]
    seal = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        roster_sha256=digest(dest),
        patients=len(roster),
        primary=len(primary),
        audited_models=len(ident),
        blocked_models=len(blocked),
        passing_unexposed_patient_screens=len(q),
        supported_untreated_screens=int(eligible.sum()),
        old23=int(primary.used23.sum()),
        old24=int(primary.historical24.sum()),
        libraries=primary.Library.value_counts().to_dict(),
        tissues=primary.OncotreeLineage.value_counts().to_dict(),
        reserved_sanger_sha256=digest(sanger_res),
    )
    if cohort == AVANA:
        seal["refit_training_sha256"] = digest(study / "refit_training.json")
        seal["retained_historical_patients"] = len(training)
        seal["excluded_historical_patients"] = len(excluded)
    (study / "roster_seal.json").write_text(json.dumps(seal, indent=2) + "\n")


def pilots(root, cohort=STUDY):
    study = root / "analyses" / cohort
    primary = root / "analyses/2026-12-05-pancrispr-landmark"
    if (study / "pilot_seal.json").exists():
        raise FileExistsError("Pilot already frozen")
    roster = pd.read_csv(study / "roster.csv")
    seal = json.loads((study / "roster_seal.json").read_text())
    if digest(study / "roster.csv") != seal["roster_sha256"]:
        raise ValueError("Roster changed")
    with np.load(primary / "inputs.npz") as train:
        pilot = train["pilot"]
    ids = roster.ScreenID.to_numpy(str)
    folder = root / "source-archives" / cohort / "pilot-responses"
    batch = 40 if cohort == AVANA else len(ids)
    vals = np.row_stack(
        [
            download(
                folder / f"batch-{i:04d}" if cohort == AVANA else folder,
                ids[i : i + batch].tolist(),
                [{"id": j} for j in pilot],
                MATRIX_URL,
            )
            for i in range(0, len(ids), batch)
        ]
    )
    keep = np.isfinite(vals).mean(1) >= 0.9
    file = study / "inputs.npz"
    np.savez_compressed(
        file,
        pilot=pilot,
        fitness=vals[keep].astype("f4"),
        ids=ids[keep],
        library=roster.Library.to_numpy(str)[keep],
        patients=roster.PatientID.to_numpy(str)[keep],
        tissues=roster.OncotreeLineage.to_numpy(str)[keep],
        primary=roster.primary.to_numpy(bool)[keep],
    )
    seal = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        input_sha256=digest(file),
        roster_sha256=digest(study / "roster.csv"),
        observed=dict(zip(ids, np.isfinite(vals).sum(1).tolist())),
        excluded=ids[~keep].tolist(),
    )
    (study / "pilot_seal.json").write_text(json.dumps(seal, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["registry", "pilots"])
    p.add_argument("root", type=Path)
    p.add_argument("--historical-holdout", action="store_true")
    args = p.parse_args()
    {"registry": registry, "pilots": pilots}[args.stage](
        args.root, AVANA if args.historical_holdout else STUDY
    )
