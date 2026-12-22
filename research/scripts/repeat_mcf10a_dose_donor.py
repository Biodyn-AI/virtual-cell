"""Reconstruct the initial assay donor from the separately acquired HMS GM stocks."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook
from repeat_mcf10a_dose_sources import read_csv, sha, write_csv


def native_rows(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        table = workbook["Data"].values
        header = next(table)
        for row in table:
            if row[0] is not None:
                yield dict(zip(header, row, strict=True))
    finally:
        workbook.close()


def donor(stage):
    raw = stage / "donor_sources"
    earlier = sorted(raw.glob("Screen2028[123]*.xlsx"))
    later = sorted(raw.glob("Screen203[56]*GRvalues.xlsx"))
    if len(earlier) != 3 or len(later) != 3:
        raise ValueError("Missing authenticated HMS endpoint acquisition")
    compounds = {}
    groups = defaultdict(list)
    metadata = {}
    for rep, p in enumerate(earlier, start=1):
        for row in native_rows(p):
            if row["Cell"] != "50583-4":
                continue
            drug = "Paclitaxel" if row["DrugName"] == "Taxol" else row["DrugName"]
            compounds[row["Small Molecule"]] = drug
            d = float(row["Small Mol Concentration (uM)"])
            key = (f"A2017-R{rep}", drug, d)
            measures = (
                row["Mean Total Cell Count Before Treatment"],
                row["Mean Total Control Cell Count"],
                row["Mean Normalized Growth Rate Inhibition Value"],
                row["Mean Total Cell Count After Treatment"],
            )
            groups[key].append(tuple(map(float, measures)))
            metadata[key] = (p.name, f"source biological replicate {rep}", "50583-4")
    ambiguous = []
    for p in later:
        operator = {"20358": "A", "20359": "B", "20360": "C"}[p.name[6:11]]
        rows = list(native_rows(p))
        occurrences = Counter((r["barcode"], r["well"]) for r in rows)
        for row in rows:
            drug = compounds[row["Small Molecule"]]
            if "agent" in row and (
                row["agent"] != drug
                or row["timepoint"] != 72
                or row["role"] != "treatment"
            ):
                raise ValueError("Incorrect donor drug or acquisition clock")
            identifier = row["barcode"], row["well"]
            if occurrences[identifier] > 1:
                ambiguous.append(
                    {
                        "file": p.name,
                        "barcode": row["barcode"],
                        "well": row["well"],
                        "drug": drug,
                        "dose": row["concentration"],
                        "pin": row.get("pin"),
                    }
                )
                continue
            isolate = row.get("cell_line", row.get("Cell"))
            if not (isolate == "50583-4" or isolate.startswith("MCF10A-GM_")):
                raise ValueError("Unexpected culture source")
            d = float(row["concentration"])
            key = (f"{operator}2019-{row['barcode']}", drug, d)
            groups[key].append(
                tuple(
                    float(row[c])
                    for c in (
                        "cell_count__time0",
                        "cell_count__ctrl",
                        "GRvalue",
                        "cell_count",
                    )
                )
            )
            metadata[key] = (p.name, row["barcode"], isolate)
    emitted, origin = [], []
    for number, (key, values) in enumerate(sorted(groups.items()), start=1):
        rep, drug, d = key
        filename, barcode, isolate = metadata[key]
        start, ctrl, gr, count = map(mean, zip(*values, strict=True))
        emitted.append(
            {
                "site": "HMS",
                "repeat": rep,
                "source_repeat": barcode,
                "line": "MCF10A-GM",
                "drug": drug,
                "dose": d,
                "source_dose": str(d),
                "source_row": number,
                "time0": start,
                "control": ctrl,
                "gr": gr,
                "count": count,
            }
        )
        origin.append(
            {
                "source_row": number,
                "filename": filename,
                "original_reagent": isolate,
                "original_barcode_or_repeat": barcode,
                "original_rows": len(values),
                "aggregation": "authors' pre-averaged group"
                if rep.startswith("A2017")
                else "mean of distinct physical well observations within original plate",
            }
        )
    # The merged receiving-data archive also publishes this donor at a coarser scale.
    # Prove correspondence using donor-only baseline, control and treated counts.
    merged = read_csv(stage / "source_sealed/grvalues_merged.csv")
    earlier_index = defaultdict(list)
    pooled = defaultdict(list)
    for (rep, drug, d), values in groups.items():
        if rep.startswith("A2017"):
            earlier_index[drug].append((d, values[0]))
        if rep.startswith(("A2019", "B2019")):
            pooled[rep[:5], drug, d].extend(values)
    matching = {}
    for tag in ("Center 1A", ""):
        old = [row for row in merged if row["center"] == tag]
        matched = 0
        for obs in old:
            drug = obs["agent"]
            d = float(obs["concentration"])
            if tag:
                candidates = [
                    v
                    for dose, v in earlier_index[drug]
                    if abs(dose - d) <= max(0.00000001, 0.00006 * d)
                ]
            else:
                candidates = [
                    tuple(map(mean, zip(*vals, strict=True)))
                    for (op, agent, dose), vals in pooled.items()
                    if agent == drug and abs(dose - d) <= max(1e-8, 1e-5 * d)
                ]
            values = [
                float(obs[k])
                for k in (
                    "cell_count__time0",
                    "cell_count__ctrl",
                    "GRvalue",
                    "cell_count",
                )
            ]
            # Native GR may be averaged before or after count projection. Source identity uses the three direct readouts.
            if any(
                all(
                    abs(c[i] - values[i]) <= max(0.01, 0.00001 * abs(values[i]))
                    for i in (0, 1, 3)
                )
                for c in candidates
            ):
                matched += 1
        matching[tag or "unattributed pooled summaries"] = {
            "rows": len(old),
            "matched_untreated_baseline_and_treated": matched,
        }
    write_csv(stage / "donor.csv", emitted)
    write_csv(stage / "donor_provenance.csv", origin)
    audit = {
        "sources": {p.name: sha(p) for p in (*earlier, *later)},
        "summary_duplicate_checks": matching,
        "records": len(emitted),
        "ambiguous_physical_records_excluded": ambiguous,
        "published_group_rows": sum(len(v) for v in groups.values()),
        "operator_plate_series": len({k[0] for k in groups}),
    }
    (stage / "donor_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    donor(parser.parse_args().stage)
