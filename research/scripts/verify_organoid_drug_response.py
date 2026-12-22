"""Independently replay main patient-balanced errors directly from XLSX using Python's standard library."""

import argparse
import hashlib
import json
from math import exp, isclose, log
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree
from zipfile import ZipFile


def xlsx_column(index):
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def assay_fractions(path):
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "23666c5e467b1f2458b7a8483ce14183429584c018c6cad4f3b6f657b2d28744"
    ):
        raise ValueError("Unexpected assay workbook")
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as workbook:
        strings = [
            node.text
            for node in ElementTree.fromstring(
                workbook.read("xl/sharedStrings.xml")
            ).iter(ns + "t")
        ]
        rows = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    cells = {}
    for cell in rows.iter(ns + "c"):
        value = cell.findtext(ns + "v")
        if value is not None:
            cells[cell.attrib["r"]] = (
                strings[int(value)] if cell.get("t") == "s" else float(value)
            )
    # The workbook has one time-series block per patient and six columns per exposure.
    organoids = {}
    for start in range(1, 20, 9):
        patient = cells["A" + str(start)]
        fractions = {}
        for row in range(start + 2, start + 6):
            hour = int(cells["A" + str(row)].split(":")[0])
            medians = []
            for treatment in range(6):
                values = [
                    cells.get(xlsx_column(2 + 6 * treatment + well) + str(row))
                    for well in range(6)
                ]
                numeric = [v for v in values if isinstance(v, float)]
                if len(numeric) != (6 if hour == 0 else 3):
                    raise ValueError("Unexpected well count for pinned workbook")
                medians.append(median(numeric))
            fractions[hour] = [v / medians[0] for v in medians]
        organoids[patient] = fractions
    return organoids


def replay(workbook, scores):
    fractions = assay_fractions(workbook)
    source, *held = sorted(
        fractions,
        key=lambda k: hashlib.sha256(("organoid-combo-1:" + k).encode()).hexdigest(),
    )
    donor = fractions[source]
    errors = {"same": {}, "early": {}}

    def add(arm, name, forecast, actual):
        errors[arm].setdefault(name, []).append(abs(forecast - actual))

    for patient in held:
        target = fractions[patient]
        for partner, combo in [(2, 4), (3, 5)]:
            donor_interaction = {
                hour: log(donor[hour][combo] / (donor[hour][1] * donor[hour][partner]))
                for hour in (72, 144, 216)
            }
            for hour, interaction in donor_interaction.items():
                observed = target[hour][combo]
                bliss = target[hour][1] * target[hour][partner]
                add("same", "bliss", bliss, observed)
                add(
                    "same",
                    "partial_interaction",
                    bliss
                    * exp(
                        0.5 * median(donor_interaction.values()) + 0.25 * interaction
                    ),
                    observed,
                )
                add(
                    "same",
                    "highest_single_agent",
                    min(target[hour][1], target[hour][partner]),
                    observed,
                )
            for hour in (144, 216):
                prior = [log(donor[72][j] / donor[0][j]) for j in (4, 5)]
                later = [log(donor[hour][j] / donor[72][j]) for j in (4, 5)]
                coefficient = sum(x * y for x, y in zip(prior, later)) / (
                    sum(x * x for x in prior) + log(1.25) ** 2
                )
                day3 = target[72][combo]
                observed = target[hour][combo]
                add(
                    "early",
                    "source_persistence",
                    day3 * exp(coefficient * log(day3 / target[0][combo])),
                    observed,
                )
                add(
                    "early",
                    "source_additive_change",
                    max(0, day3 + donor[hour][combo] - donor[72][combo]),
                    observed,
                )
                add("early", "carry_day3", day3, observed)
    verified = {}
    for arm, methods in errors.items():
        verified[arm] = {}
        for name, absolute_errors in methods.items():
            average = mean(absolute_errors)
            if not isclose(
                average, scores[arm]["methods"][name]["mae"], rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError(f"Raw replay disagrees for {arm} {name}")
            verified[arm][name] = average
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(replay(args.workbook, json.loads(args.scores.read_text())), indent=2)
    )
