"""Reproduce nine protein-normalized MCF10A metabolite contrasts from Hillis et al."""
import csv
import hashlib
import io
import json
import math
import statistics
import urllib.request
import zipfile


URL = "https://osf.io/download/x54zv/"
SHA = "cadf79f52f67b71939650efebb44551dda9c32b8a894b1b15e06b3152e2e00a1"
RUNS = ["ALH210325", "ALH210326"]
TARGETS = ["ATP", "ADP", "AMP", "lactate", "phosphoenolpyruvate", "3-phosphoglycerate",
           "glucose-6-phosphate", "fructose-6-phosphate", "Fructose 1,6-bisphosphate"]
GROUPS = ["DMSO", "EGF_24h", "EGF_48h"]


def contrasts(values):
    if len(values) != 2 or any(len(run) != 9 for run in values):
        raise ValueError("two experiments with three triplicates required")
    ratios = []
    for run in values:
        if any(not math.isfinite(x) or x < 0 for x in run):
            raise ValueError("invalid abundance")
        means = [statistics.mean(run[i:i+3]) for i in (0, 3, 6)]
        if min(means) <= 0:
            raise ValueError("unquantifiable group")
        ratios.append([m/means[0] for m in means[1:]])
    return ratios, [statistics.geometric_mean(pair) for pair in zip(*ratios)]


def main():
    with urllib.request.urlopen(URL, timeout=30) as response:
        body = response.read(1_646_000)
    if len(body) != 1_645_999 or hashlib.sha256(body).hexdigest() != SHA:
        raise ValueError("published OSF archive changed")
    archive = zipfile.ZipFile(io.BytesIO(body))
    checksums = {}

    def table(name):
        text = archive.read("03_Figure_3/B/"+name)
        if name.endswith(("Analyzed_MA.csv", "Both_Metab.csv")):
            checksums[name] = hashlib.sha256(text).hexdigest()
        return list(csv.reader(io.StringIO(text.decode("utf-8-sig")),
                               delimiter="\t" if name.endswith(".txt") else ","))

    def unique(matrix, label):
        row, = [r for r in matrix if r[0] == label]
        return row

    combined = table("02_MetaboAnalyst/Both_Metab.csv")
    ids = table("01_data_input/MA_IDs.txt")
    columns = [f"{g}_{j}" for g in GROUPS for j in (1, 2, 3)]
    if combined[0][1:19] != [f"{g}_{j+1}" for g in GROUPS for j in range(6)]:
        raise ValueError("combined sample order changed")
    measurements = {target: {"values": [], "dilution_r": []} for target in TARGETS}
    maximum_error = 0.
    for batch_index, batch in enumerate(RUNS):
        raw = table(f"01_data_input/{batch}_df.txt")
        dc = table(f"01_data_input/{batch}_dc.txt")
        metadata = table(f"01_data_input/{batch}_metadata.csv")
        processed = table(f"01_data_output/{batch}_Metabolomics_Analyzed_MA.csv")
        if ([r[2].replace(" ", "_") for r in metadata[1:10]] != columns or
                processed[0][1:10] != columns or metadata[1][9] != "No" or
                any(r[4] != "72h" for r in metadata[1:10])):
            raise ValueError("source sample order/harvest changed")
        if [r[1] for r in dc[1:7]] != ["MCF10A "+g.replace("_"," ") for g in GROUPS for _ in range(2)]:
            raise ValueError("parallel protein assay order changed")
        protein = [statistics.mean(float(r[2]) for r in dc[i:i+2]) for i in (1, 3, 5)]
        for target, series in measurements.items():
            source, = [r[0] for r in ids if len(r) == 2 and r[1] == target
                       and any(v[0] == r[0] for v in raw)]
            raw_row = unique(raw, source)
            peak = [float(v) for v in raw_row[1:10]]
            normalized = [v/protein[i//3] for i, v in enumerate(peak)]
            expected = [v/statistics.mean(normalized[:3]) for v in normalized]
            exported = [float(v) for v in unique(processed, target)[1:10]]
            err = max(abs(a-b) for a, b in zip(expected, exported))
            merged = unique(combined, target)
            combined_values = [float(merged[1+6*g+3*batch_index+j]) for g in range(3) for j in range(3)]
            if err > 1e-8 or exported != combined_values:
                raise ValueError("raw area, protein normalization or combined export disagrees")
            maximum_error = max(maximum_error, err)
            series["values"].append(exported)
            series["dilution_r"].append(statistics.correlation(list(map(float, raw_row[-3:])), [1., .3, .1]))
    for series in measurements.values():
        ratios, geometric = contrasts(series["values"])
        series["run_ratios"] = ratios
        series["geometric_means"] = geometric
    return {"archive": URL, "archive_sha256": SHA, "member_sha256": checksums,
            "runs": RUNS, "n_biological": 2, "within_run_order": columns,
            "ratio_order_hours": [24, 48], "largest_reconstruction_error": maximum_error,
            "metabolites": measurements}


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, allow_nan=False, separators=(",", ":")))
