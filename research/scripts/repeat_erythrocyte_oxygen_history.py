"""Reconstruct historically labeled blood-gas panels from three independent sources."""

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook
from repeat_erythrocyte_oxygen_source import number, valid_gases, write_csv, write_json


def unique_sample(fields):
    """Require a single numerical observation per gas within a physical panel."""
    selected = {}
    for key in ("po2", "pco2", "ph", "sat"):
        values = {number(value) for value in fields.get(key, [])}
        if len(values) != 1:
            return None
        selected[key] = values.pop()
    po2, co2, ph = (selected[key] for key in ("po2", "pco2", "ph"))
    if not valid_gases(po2, co2, ph) or not 0 <= selected["sat"] <= 100:
        return None
    return {
        "po2_37": po2,
        "pco2": co2,
        "ph": ph,
        "so2": selected["sat"],
        "coox_panel": bool(fields.get("methb") or fields.get("cohb")),
    }


def compressed_rows(path):
    with gzip.open(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


def boston(path):
    labels = {
        "50817": "sat",
        "50818": "pco2",
        "50820": "ph",
        "50821": "po2",
        "50814": "methb",
        "50805": "cohb",
    }
    assays = defaultdict(lambda: defaultdict(set))
    times = {}
    for row in compressed_rows(path / "labevents.csv.gz"):
        label = labels.get(row["itemid"])
        if label is None:
            continue
        key = (row["subject_id"], row["specimen_id"])
        assays[key][label].add(row["valuenum"])
        if key in times and times[key] != row["charttime"]:
            raise ValueError(f"Inconsistent original specimen time {key}")
        times[key] = row["charttime"]
    return [
        {
            "cohort": "Boston",
            "site": "BIDMC",
            "person": person,
            "encounter": person,
            "clock": times[person, panel],
            "original": panel,
            **sample,
        }
        for (person, panel), fields in assays.items()
        if (sample := unique_sample(fields)) is not None
    ]


def eicu(path):
    # Region excludes the receiving US hospital and the historical Boston site.
    sites = {
        r["hospitalid"]: r["region"]
        for r in compressed_rows(path / "eicu_hospital.csv.gz")
        if r["region"] in ("Midwest", "South")
    }
    visits = {
        r["patientunitstayid"]: r
        for r in compressed_rows(path / "eicu_patient.csv.gz")
        if r["hospitalid"] in sites
    }
    labels = {
        "O2 Sat (%)": "sat",
        "paCO2": "pco2",
        "pH": "ph",
        "paO2": "po2",
        "Methemoglobin": "methb",
        "Carboxyhemoglobin": "cohb",
    }
    assays = defaultdict(lambda: defaultdict(set))
    for row in compressed_rows(path / "eicu_lab.csv.gz"):
        label = labels.get(row["labname"])
        if label and row["patientunitstayid"] in visits:
            assays[row["patientunitstayid"], int(row["labresultoffset"])][label].add(
                row["labresult"]
            )
    accepted = []
    for (visit, minute), fields in assays.items():
        sample = unique_sample(fields)
        if sample is None:
            continue
        subject = visits[visit]
        accepted.append(
            {
                "cohort": "eICU",
                "site": "eICU/" + subject["hospitalid"],
                "person": subject["uniquepid"],
                "encounter": visit,
                "clock": minute,
                "original": f"{visit}/{minute}",
                **sample,
            }
        )
    # Inter-visit ordering is unavailable. Use a single deterministic ICU stay.
    first = {}
    for row in accepted:
        person = row["person"]
        first[person] = min(
            first.get(person, int(row["encounter"])), int(row["encounter"])
        )
    return [r for r in accepted if int(r["encounter"]) == first[r["person"]]]


def amsterdam(path):
    sheet = load_workbook(
        path / "native/Amsterdam.xlsx", read_only=True, data_only=True
    ).worksheets[0]
    accepted = []
    for index, row in enumerate(list(sheet.values)[1:], 2):
        if row[0] != "intensive_care_unit_aumc":
            continue
        ph, co2, oxygen, saturation = map(number, [row[5], row[6], row[7], row[9]])
        if valid_gases(oxygen, co2, ph) and 0 <= saturation <= 1:
            accepted.append(
                {
                    "cohort": "Amsterdam",
                    "site": "Amsterdam_ICU",
                    "person": "",
                    "encounter": "",
                    "clock": "",
                    "original": str(index),
                    "po2_37": oxygen,
                    "pco2": co2,
                    "ph": ph,
                    "so2": 100 * saturation,
                    "coox_panel": True,
                }
            )
    return accepted


def project(source, historical):
    rows = boston(historical) + eicu(historical) + amsterdam(source)
    write_csv(historical / "observed.csv", rows)
    summary = {}
    for cohort in sorted({r["cohort"] for r in rows}):
        subset = [r for r in rows if r["cohort"] == cohort]
        counts = Counter(r["person"] for r in subset if r["person"])
        summary[cohort] = {
            "samples": len(subset),
            "linked_subjects": len(counts),
            "paired_subjects": sum(v > 1 for v in counts.values()),
            "paired_targets": sum(v - 1 for v in counts.values()),
            "hospitals": len({r["site"] for r in subset}),
            "coreported_coox_panel": sum(r["coox_panel"] for r in subset),
        }
    write_json(historical / "observed_receipt.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("historical", type=Path)
    project(**vars(cli.parse_args()))
