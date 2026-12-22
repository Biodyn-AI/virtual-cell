"""Read the two published MCF10A withdrawal assays with their original sample keys."""
from collections import Counter, defaultdict
import csv
import gzip
import math
import re
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def worksheet(path):
    # These two pinned workbooks each have a single sheet; preserve sparse columns
    # and duplicate sample headers, which spreadsheet dataframe readers can rename.
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        strings = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in sheet.findall(".//m:row", ns):
            fields = {}
            for cell in row:
                value = cell.findtext("m:v", None, ns)
                if value is not None:
                    column = re.match("[A-Z]+", cell.attrib["r"]).group()
                    fields[column] = strings[int(value)] if cell.get("t") == "s" else float(value)
            rows.append(fields)
    return rows


def jain(directory, references):
    key = worksheet(directory / "nanostring_samples_key.xlsx")
    header, *rows = worksheet(directory / "nanostring_raw_data.xlsx")
    tube_counts = Counter(header.values())
    columns = {tube: col for col, tube in header.items() if tube_counts[tube] == 1}
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    duration = None
    for row in key:
        if match := re.match(r"(13|22) days tgf treatment", str(row.get("C", ""))):
            duration = int(match[1])
        tube = row.get("D")
        if tube in columns:
            clock, arm, _ = re.fullmatch(r"(\d+)\s*day ([vt])-(\d)", row["E"]).groups()
            groups[duration][int(clock)][arm].append(columns[tube])
    if set(groups) != {13, 22} or any(set(clocks) != {0, 6, 12, 18} for clocks in groups.values()):
        raise ValueError("Incomplete NanoString sample key")
    counts = {r["A"]: r for r in rows if "A" in r}
    if len(counts) != len(rows):
        raise ValueError("Missing or repeated NanoString probe")
    endogenous = {g for g, r in counts.items() if r.get("E") == "Endogenous"}
    observed, sizes = {}, {}
    for duration, clocks in groups.items():
        used = [col for arms in clocks.values() for cols in arms.values() for col in cols]
        if len(used) != len(set(used)):
            raise ValueError("A physical NanoString tube was assigned twice")
        offset = {col: mean(math.log2(counts[g][col]) for g in references) for col in used}
        genes = sorted(g for g in endogenous if min(counts[g][col] for col in used) >= 10)
        observed[duration], sizes[duration] = {}, {}
        for clock, arms in clocks.items():
            if set(arms) != {"v", "t"}:
                raise ValueError("Missing matched NanoString arm")
            sizes[duration][clock] = {arm: len(cols) for arm, cols in arms.items()}
            observed[duration][clock] = {
                g: mean(math.log2(counts[g][c]) - offset[c] for c in arms["t"])
                - mean(math.log2(counts[g][c]) - offset[c] for c in arms["v"]) for g in genes}
    return observed, endogenous, sizes


def johnson(directory, targets):
    samples = {}
    for matrix in sorted(directory.glob("*_series_matrix.txt.gz")):
        with gzip.open(matrix, "rt") as stream:
            metadata = {r[0]: r[1:] for r in csv.reader(stream, delimiter="\t") if r and
                        r[0] in {"!Sample_geo_accession", "!Sample_title"}}
        samples.update(zip(metadata["!Sample_title"], metadata["!Sample_geo_accession"]))
    if len(samples) != 31:
        raise ValueError("Expected two Johnson replicate series with 31 libraries")
    with gzip.open(directory / "GSE145850_Rep2_FPKM.txt.gz", "rt") as stream:
        ids = defaultdict(set)
        symbols = defaultdict(set)
        for r in csv.DictReader(stream, delimiter="\t"):
            ids[r["Gene_Symbol"]].add(r["Gene_ID"])
            symbols[r["Gene_ID"]].add(r["Gene_Symbol"])
    selected = {i: g for g in targets for i in ids[g] if len(ids[g]) == len(symbols[i]) == 1}
    with gzip.open(directory / "GSE145850_raw_counts_GRCh38.p13_NCBI.tsv.gz", "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        first, *gsm = next(reader)
        if first != "GeneID" or set(gsm) != set(samples.values()) or len(gsm) != len(samples):
            raise ValueError("Raw count columns do not match the sample metadata")
        totals, rows = [0] * len(gsm), {}
        for gid, *fields in reader:
            values = [int(x) for x in fields]
            if len(values) != len(gsm) or min(values) < 0:
                raise ValueError("Invalid NCBI count row")
            totals = [a + b for a, b in zip(totals, values)]
            if gid in selected:
                gene = selected[gid]
                if gene in rows:
                    raise ValueError("Duplicate target row in NCBI matrix")
                rows[gene] = values
    index = {title: gsm.index(sample) for title, sample in samples.items()}
    output = {kind: {} for kind in ("interpolated", "day2", "day20")}
    for duration in (4, 10):
        series = []
        for rep in (1, 2):
            controls = [index[f"Untreated_D{d}_Rep{rep}"] for d in (2, 20)]
            points = {0: index[f"{duration}dTGFB_Rep{rep}"]}
            prefix = "4TGFB" if duration == 4 else "10dTGFB"
            points.update({d: index[f"{prefix}_{d}dwithdrawn_Rep{rep}"] for d in (2, 4, 6, 10)})
            series.append((controls, points))
        used = {i for controls, points in series for i in (*controls, *points.values())}
        genes = sorted(g for g, row in rows.items() if min(row[i] for i in used) >= 10)
        log_abundance = {g: {i: math.log2(rows[g][i] / totals[i]) for i in used} for g in genes}
        for kind, observations in output.items():
            observations[duration] = {}
            for day in (0, 2, 4, 6, 10):
                weight = {"interpolated": (duration + day - 2) / 18, "day2": 0., "day20": 1.}[kind]
                observations[duration][day] = {
                    g: mean(row[points[day]] - ((1 - weight) * row[a] + weight * row[b])
                            for (a, b), points in series) for g, row in log_abundance.items()}
    return output
