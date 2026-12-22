"""Read the author-classified MCF10A CDK2 reporter traces in Extended Data Fig. 10b."""
import argparse
import math
from pathlib import Path
from statistics import mean, median

from score_flat90_transfer import RESULTS, save, sha

SOURCE_SHA = "844f5225633b7c95065025aadc8019d5c3f68f7db18902e59562b976a88550d9"
SHEET = "Extended Data Fig. 10b,e"
BLOCKS = {"Mock": (9, 11), "Mitogen+DMSO": (212, 213),
          "Mitogens+PFK15": (415, 416), "Mitogens+PFK15+wash": (618, 619)}


def summarize_traces(cells, time_hours, selected_hours):
    ids = [cell_id for cell_id, _, _ in cells]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Cell IDs must be unique within each condition")
    if any(flag not in (0, 1) or len(trace) != len(time_hours) for _, flag, trace in cells):
        raise ValueError("Missing cycling label or unexpected trace width")
    indices = {round(hour, 6): i for i, hour in enumerate(time_hours)}
    if len(indices) != len(time_hours) or indices.get(0) != 0:
        raise ValueError("Time grid must contain a unique baseline at column zero")
    hours = {}
    for hour in selected_hours:
        observed, matched = [], []
        for _, _, trace in cells:
            # Laboratory missing values are the literal string NaN. Keep their denominator visible.
            value, first = float(trace[indices[hour]]), float(trace[0])
            if math.isfinite(value):
                observed.append(value)
                if math.isfinite(first):
                    matched.append(value - first)
        hours[str(hour)] = dict(observed=len(observed), matched_baseline=len(matched),
                                median_activity=median(observed) if observed else None,
                                median_within_cell_change=median(matched) if matched else None)
    cycling = sum(flag for _, flag, _ in cells)
    return dict(cells=len(cells), cycling=cycling, cycling_fraction=cycling / len(cells), hours=hours)


def pool(values):
    observations = [value for value in values if value is not None]
    if not observations or not all(math.isfinite(value) for value in observations):
        raise ValueError("Missing or invalid quantitative measurements")
    return dict(number_measured=len(observations), mean=mean(observations), median=median(observations))


def rate_balance(readings):
    complete = 0
    incomplete, discrepancies = [], []
    for row, condition, total, glycolysis, oxphos in readings:
        values = [total, glycolysis, oxphos]
        if all(v is None for v in values):
            continue
        if any(v is None for v in values):
            incomplete.append(dict(row=row, condition=condition, values=values))
            continue
        complete += 1
        difference = round(total - glycolysis - oxphos, 6)
        if abs(difference) > .02:
            discrepancies.append(dict(row=row, condition=condition, residual=difference))
    return dict(complete_triplets=complete, incomplete=incomplete, above_rounding_tolerance=discrepancies)


def metabolic_and_translation_readouts(workbook):
    enzyme = list(workbook["Fig. 4"].iter_rows(min_row=54, max_row=93, max_col=24, values_only=True))
    atp = {}
    for heading, start in (("Total ATP", 2), ("Glycolytic ATP", 10), ("Oxphos ATP", 18)):
        if enzyme[0][start] != heading:
            raise ValueError("Unexpected Seahorse ATP rate heading")
        atp[heading] = {enzyme[1][j]: pool(row[j] for row in enzyme[2:18]) for j in range(start, start+6)}
    # Retain all three unmodified source columns, including the submitted discrepancy.
    balance = rate_balance((number, enzyme[1][j], row[j], row[j+8], row[j+16])
                           for number, row in enumerate(enzyme[2:18], 56) for j in range(2, 8))
    ecar = {enzyme[23][j]: pool(row[j] for row in enzyme[24:]) for j in range(2, 7)}
    if "PFK15" not in ecar or set(atp["Glycolytic ATP"]) != set(enzyme[1][2:8]):
        raise ValueError("Missing declared metabolic condition")
    # The submitted fluorescence matrix provides four columns. The representative PFK15
    # micrograph shown in panel 9k does not supply another source column in panel 9l.
    ranges = workbook["Extended data fig. 9"].iter_rows(min_row=108, min_col=5, max_col=8, values_only=True)
    conditions = next(ranges)
    if conditions != ("Quiescent", "Mit. Stim.+EV", "Mit. Stim.+Cdh1-T129A", "Mit. Stim.+Cdh1-T129D"):
        raise ValueError("Unexpected labels in single-cell OPP fluorescence table")
    fluorescence = {label: pool(column) for label, column in zip(conditions, zip(*ranges))}
    return dict(ATP_rate_pmol_per_minute_per_1000_cells=atp, ATP_rate_balance=balance, normalized_basal_ECAR=ecar,
                single_cell_log_OPP=fluorescence,
                denominators="ATP and ECAR report source wells; OPP reports cells. Experiment IDs are unavailable.")


def read_author_workbook(path):
    from openpyxl import load_workbook
    if sha(path) != SOURCE_SHA:
        raise ValueError("Unexpected Paul et al. author workbook digest")
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(workbook[SHEET].values)
        related = metabolic_and_translation_readouts(workbook)
    finally:
        workbook.close()
    header = rows[9]
    time_hours = header[1:117]
    if header[0] != "Time since treatment (hrs)" or header[118] != "cycling logical":
        raise ValueError("Unexpected activity or cycling label")
    if not all(abs(hour - i / 5) < 1e-8 for i, hour in enumerate(time_hours)):
        raise ValueError("Expected 12-minute recordings between 0 and 23 hours")
    arms = {}
    for condition, (title_row, first_row) in BLOCKS.items():
        if rows[title_row - 1][0] != condition:
            raise ValueError(f"Wrong treatment label for {condition}")
        cells = [(row[0], row[118], row[1:117]) for row in rows[first_row-1:first_row+199]]
        if [cell[0] for cell in cells] != list(range(1, 201)):
            raise ValueError(f"Expected 200 numbered traces under {condition}")
        arms[condition] = summarize_traces(cells, time_hours, [0, 6, 12, 18, 23])
    vehicle = arms["Mitogen+DMSO"]["cycling_fraction"]
    return dict(source_sha256=SOURCE_SHA, worksheet=SHEET, source_time_hours=[round(h, 2) for h in time_hours],
                conditions=arms, cycling_fraction_minus_mitogen_vehicle={
                    condition: arm["cycling_fraction"] - vehicle for condition, arm in arms.items()},
                metabolic_and_OPP_assays=related,
                unit="individual authors' reporter traces, biological replication unavailable in this panel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    arguments = parser.parse_args()
    save(RESULTS / "paul_pfk_cdk2_activity.json.gz", read_author_workbook(arguments.workbook))
