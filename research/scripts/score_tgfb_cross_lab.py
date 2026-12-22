"""Evaluate the signed original and delayed TGFβ RNA responses on Iowa and Boston cultures."""
import argparse
import csv
import gzip
import io
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from score_flat90_transfer import REG, HGNC_SHA, RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL, summaries

DELAY = RESULTS / "tgfb_smad_freiburg_delay_forecasts.json.gz"
DELAY_SHA = "1de21ad28a4f98fe1f524af7b23c76281ec366c16cc7a80da11a9735c3d5af09"


def paired_clock(log_abundance, pairs):
    return [float(log_abundance[treatment] - log_abundance[control]) for control, treatment in pairs]


def sum_transcripts(rows, genes_by_transcript):
    amounts = defaultdict(lambda: [0., 0., 0])
    seen = set()
    for row in rows:
        transcript = row["target_id"].split(".")[0]
        gene = genes_by_transcript.get(transcript)
        if gene is None:
            continue
        require(transcript not in seen, "Repeated registered transcript")
        seen.add(transcript)
        count, tpm = float(row["est_counts"]), float(row["tpm"])
        require(np.isfinite([count, tpm]).all() and min(count, tpm) >= 0, "Invalid source quantification")
        amounts[gene][0] += count
        amounts[gene][1] += tpm
        amounts[gene][2] += 1
    return amounts


def geo_design(path):
    # Some GEO series contain several description fields. The sample-number field is needed for Iowa.
    fields = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if row and row[0] == "!series_matrix_table_begin":
                break
            if row and row[0] in ("!Sample_title", "!Sample_description", "!Sample_geo_accession"):
                fields[row[0]].append(row[1:])
    return fields


def iowa_early(directory, roster, annotation=None):
    table = directory / "GSE125280_RAW.tar"
    require(sha(table) == "344cc1c6a0fb90165d0036cf656ca2ca336d85678d6da585e19a5c2b2abefb2f", "Wrong Iowa RNA source")
    if annotation is None:
        annotation = read_json(REG)["genes"]
    by_transcript = {}
    for gene, row in roster.items():
        require(row["id"] == annotation[gene]["id"], "Changed Iowa gene identity")
        for transcript in annotation[gene]["transcripts"]:
            name = transcript.split(".")[0]
            require(by_transcript.setdefault(name, gene) == gene, "Degenerate transcript-gene assignment")
    design = geo_design(directory / "GSE125280_series_matrix.txt.gz")
    by_gsm = dict(zip(design["!Sample_geo_accession"][0], design["!Sample_title"][0], strict=True))
    libraries = {}
    with tarfile.open(table) as source:
        for member in source.getmembers():
            gsm = member.name.split("_")[0]
            with gzip.open(source.extractfile(member), "rt") as stream:
                libraries[by_gsm[gsm]] = sum_transcripts(csv.DictReader(stream, delimiter="\t"), by_transcript)
    ordered = [libraries[f"MCF10A-scramble shRNA{treatment} rep{r}"] for treatment in ("", "-TGFβ1-1.5hr") for r in (1, 2)]
    observed, supports = {}, {}
    for gene in roster:
        amounts = [lib.get(gene, [0., 0., 0]) for lib in ordered]
        if min(a[0] for a in amounts[:2]) >= 10:
            require(len({a[2] for a in amounts}) == 1, "Different Iowa index between libraries")
            observed[gene] = {90: paired_clock(np.log2([a[1] + .1 for a in amounts]), [(0, 2), (1, 3)])}
            supports[gene] = amounts
    return observed, dict(source_sha256=sha(table), libraries=by_gsm, counts_tpm_transcripts=supports)


def iowa_late(directory, roster, hour=24):
    source = directory / "GSE74377_RNAseq_DESeq2.xlsx.gz"
    require(sha(source) == "ebecf069caaa0b1f50a9050ff573aa01df9990f0914cca2ec61f53740d533cae", "Wrong Iowa DESeq2 workbook")
    design = geo_design(directory / "GSE74377_series_matrix.txt.gz")
    names = next(x for x in design["!Sample_description"] if all(s.startswith("Sample ") for s in x))
    by_name = dict(zip(design["!Sample_title"][0], names, strict=True))
    with gzip.open(source, "rb") as packed, zipfile.ZipFile(io.BytesIO(packed.read())) as workbook:
        strings = ["".join(s.itertext()) for s in ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))]
        rows = iter(ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml")).findall(".//{*}row"))
        header = {strings[int(c.findtext("{*}v"))]: c.get("r")[:-1] for c in next(rows)}
        columns = [header[by_name[f"MCF10A/Mock-{t} rep{r}"]] for t in ("NC", f"TGFβ1-{hour}hr") for r in (1, 2)]
        observed = {}
        for row in rows:
            cells = {c.get("r").rstrip("0123456789"): c for c in row}
            gene_cell = cells.get("A")
            if gene_cell is None or gene_cell.get("t") != "s":
                continue
            gene = strings[int(gene_cell.findtext("{*}v"))]
            if gene in roster:
                require(gene not in observed, "Ambiguous workbook gene")
                values = [float(cells[c].findtext("{*}v")) for c in columns]
                observed[gene] = {hour * 60: paired_clock(values, [(0, 2), (1, 3)])}
    return observed, dict(source_sha256=sha(source), columns=columns, sample_labels=by_name)


def boston(directory, hgnc, roster, clocks=((240, "TGF_4_hours"), (1440, "TGF_day_1")), expected_hgnc=HGNC_SHA):
    require(sha(hgnc) == expected_hgnc, "Wrong Entrez-gene identity table")
    by_id = {}
    with hgnc.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            g = row["symbol"]
            if g in roster and row["status"] == "Approved":
                require(row["ensembl_gene_id"] == roster[g]["id"] and row["entrez_id"] not in by_id, "Ambiguous array gene")
                by_id[row["entrez_id"] + "_at"] = g
    matrix = directory / "GSE193985_series_matrix.txt.gz"
    design = geo_design(matrix)
    gsms = dict(zip(design["!Sample_title"][0], design["!Sample_geo_accession"][0], strict=True))
    observed = {}
    with gzip.open(matrix, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        for fields in reader:
            if fields == ["!series_matrix_table_begin"]:
                break
        header = next(reader)
        index = [header.index(gsms["Untreated_Control"])] + [header.index(gsms[name]) for _, name in clocks]
        for fields in reader:
            if fields == ["!series_matrix_table_end"]:
                break
            gene = by_id.get(fields[0])
            if gene:
                require(gene not in observed, "Duplicate primary array probe")
                values = [float(fields[i]) for i in index]
                observed[gene] = {clock: paired_clock(values, [(0, i)]) for i, (clock, _) in enumerate(clocks, 1)}
    return observed, dict(source_sha256=sha(matrix), hgnc_sha256=expected_hgnc, samples=gsms)


def run(directory, hgnc):
    require(sha(SEALED) == SEAL and sha(DELAY) == DELAY_SHA and sha(REG) ==
            "88050c69f909979e87304e5ad7e9b2b0ef63ded773ab9d2aff866fc8a440fb36", "Forecast or gene identities changed")
    original, delayed = read_json(SEALED), read_json(DELAY)
    roster = original["genes"]
    require(delayed["variants"]["delay"]["predicted_log2"] == delayed["variants"]["delay_and_gain"]["predicted_log2"],
            "Both signed alternatives were identical at enrollment")
    delayed_roster = {g: {**v, "predicted_log2": delayed["variants"]["delay"]["predicted_log2"][g]} for g, v in roster.items()}
    assessments = {}
    for label, dose, source in [("Iowa_90min", 200., iowa_early(directory, roster)),
                                ("Iowa_24h", 200., iowa_late(directory, roster)),
                                ("Boston_4h_24h", 400., boston(directory, hgnc, roster))]:
        observations, evidence = source
        assessments[label] = dict(original=summaries(original, observations, dose),
                                  delayed=summaries({**original, "genes": delayed_roster}, observations, dose),
                                  evidence=evidence)
    return dict(assessments=assessments, original_sha256=SEAL, delay_sha256=DELAY_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("hgnc", type=Path)
    args = parser.parse_args()
    save(RESULTS / "tgfb_smad_iowa_boston_rna.json.gz", run(args.directory, args.hgnc))
