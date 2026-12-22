"""Prepare time-limited HMS vehicle-count prefixes and independently score sealed forecasts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from lineage_clock import load, save

RECORDS = ("20309", "20310", "20311")
TARGETS = [30., 36., 42., 48.]
IDENTITY = ("DrugName", "Small Molecule", "Small Mol Concentration (uM)", "Assay Plate", "Time Point (hr)")
VALUE = ("Assay Well", "Total Control Cell Count", "Total Cell Count Before Treatment", "Total Cell Count After Treatment")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical_rows(path, until, allowed=None):
    """Read only visit IDs/clocks from future rows unless a scorer requests an explicit bracket."""
    with ZipFile(path) as archive:
        strings = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        with archive.open("xl/worksheets/sheet3.xml") as stream:
            columns = None
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag.split("}")[-1] != "row":
                    continue
                cells = {cell.get("r").rstrip("0123456789"): cell for cell in row}
                def value(column):
                    cell = cells.get(column)
                    if cell is None:
                        return ""
                    v = cell.findtext("{*}v", "")
                    return strings[int(v)] if cell.get("t") == "s" and v else v
                if columns is None:
                    columns = {value(k): k for k in cells}
                    if not set(IDENTITY + VALUE) <= columns.keys():
                        raise ValueError("Technical workbook columns differ")
                else:
                    drug, small, dose, plate, clock = (value(columns[k]) for k in IDENTITY)
                    if drug == "-" and not small and float(dose) == 0.:
                        h = float(clock)
                        if h <= until:
                            well, g, x0, raw = (value(columns[k]) for k in VALUE)
                            yield plate, h, (well, float(g), float(x0), float(raw))
                        elif allowed and h in allowed.get(plate, ()):
                            # Interpolation for an explicitly authorized scoring target
                            # needs only its control summary, never its individual well counts.
                            yield plate, h, (None, float(value(columns[VALUE[1]])), None, None)
                        else:
                            yield plate, h, None
                row.clear()


def bracket(times, h):
    times = np.asarray(sorted(times))
    i = int(np.searchsorted(times, h))
    if i < len(times) and times[i] == h:
        return [float(h), float(h)]
    if i == 0 or i == len(times):
        raise ValueError(f"Target {h:g} has no two-sided source bracket")
    return [float(times[i-1]), float(times[i])]


def interpolate(times, counts, h, log=False):
    bracket(times, h)
    if log:
        return float(np.exp(np.interp(h, times, np.log(counts))))
    return float(np.interp(h, times, counts))


def paired(plates):
    if len(plates) != 2:
        raise ValueError("Expected two technical plates per recording")
    n = min(len(pl["hours"]) for pl in plates.values())
    aligned = np.array([pl["hours"][:n] for pl in plates.values()])
    if n == 0 or np.any(np.diff(aligned, axis=1) <= 0) or np.any(abs(aligned[0] - aligned[1]) > 1.5):
        raise ValueError("First-day technical acquisition rounds cannot be paired")
    return aligned.mean(0).tolist(), np.mean([pl["counts"][:n] for pl in plates.values()], axis=0).tolist()


def read_record(path, cutoff=0., allowed=None):
    times = defaultdict(set)
    values = defaultdict(lambda:defaultdict(set))
    baseline, wells, samples = defaultdict(set), defaultdict(set), defaultdict(lambda:defaultdict(list))
    for plate, h, row in physical_rows(path, cutoff, allowed):
        times[plate].add(h)
        if row is None:
            continue
        well, g, before, count = row
        values[plate][h].add(g)
        if well is not None:
            wells[plate].add(well)
            baseline[plate].add(before)
            samples[plate][h].append(count)
    result = {}
    for plate, readings in sorted(values.items()):
        if any(len(v) != 1 or next(iter(v)) <= 0 for v in readings.values()):
            raise ValueError("Conflicting or nonpositive published plate control")
        t = sorted(readings)
        output = {"hours": t, "counts": [next(iter(readings[h])) for h in t]}
        if samples[plate]:
            discrepancies = []
            for h, obs in samples[plate].items():
                ordered = sorted(obs)
                trim = len(obs)//4
                own = np.mean(ordered[trim:len(obs)-trim])
                discrepancies.append(float(abs(own - next(iter(readings[h])))))
            if len(baseline[plate]) != 1 or len(wells[plate]) != 14:
                raise ValueError("Control well identifiers or the matched baseline differ")
            output.update(well_ids=sorted(wells[plate]), matched_x0=next(iter(baseline[plate])),
                          rows_per_visit=sorted({len(q) for q in samples[plate].values()}),
                          max_recomputed_trimmed_control_disagreement=max(discrepancies))
        result[plate] = output
    return result, times


def source_paths(raw):
    manifest = json.loads((raw.parent / "receipts/sources.json").read_text())
    paths = {}
    for record in RECORDS:
        p, = raw.glob("Screen"+record+"_*.xlsx")
        if digest(p) != manifest[p.name]["sha256"]:
            raise ValueError("HMS workbook changed")
        paths[record] = p
    return paths


def prefix(raw, cutoff):
    recordings = {}
    for record, p in source_paths(raw).items():
        plates, times = read_record(p, cutoff)
        t, y = paired(plates)
        recordings[record] = {"hours": t, "counts": y, "plates": plates, "source_sha256": digest(p),
                              "brackets": {k: {str(h): bracket(v, h) for h in (24, 30, 36, 42, 48, 72)}
                                           for k, v in times.items()}}
    return {"cutoff": cutoff, "target_hours": TARGETS if cutoff == 24 else [72.], "recordings": recordings}


def outcomes(raw, receiving_prefix, targets):
    records = load(receiving_prefix)["recordings"]
    anchors = {r: v["hours"][-1] for r,v in records.items()}
    outputs = {}
    for rec, path in source_paths(raw).items():
        if digest(path) != records[rec]["source_sha256"]:
            raise ValueError("Source differs from receiving lock")
        _, times = read_record(path)
        queries = sorted(set([*targets, *anchors.values()]))
        brackets = {k:{str(h): bracket(t,h) for h in queries} for k,t in times.items()}
        required = {k:{t for pair in v.values() for t in pair} for k,v in brackets.items()}
        plates, _ = read_record(path, allowed=required)
        def measurements(hour, log):
            return {k:interpolate(v["hours"], v["counts"], hour, log=log) for k,v in plates.items()}
        values = [measurements(h, False) for h in targets]
        outputs[rec] = {"observed": [float(np.mean(list(v.values()))) for v in values], "by_plate": values,
                        "brackets": brackets, "log_interpolated_counts_at_anchor": {
                            r:float(np.mean(list(measurements(t, True).values()))) for r,t in anchors.items()}}
    return {"prefix_sha256": digest(receiving_prefix), "target_hours": targets, "anchors": anchors,
            "recordings": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefix24","prefix48","outcomes48","outcomes72"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args()
    if args.mode.startswith("prefix"):
        payload = prefix(args.raw, int(args.mode[6:]))
    else:
        payload = outcomes(args.raw, args.prefix, TARGETS if args.mode == "outcomes48" else [72.])
    save(args.output,payload)
    print(digest(args.output))
