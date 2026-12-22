"""Score a preselected DUSP6 RNA forecast in a second public MCF10A study."""
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import urllib.request


GENE = "ENSG00000139318.7"
TRANSCRIPTS = {
    "ENST00000279488.7": ("DUSP6-001", "protein_coding"),
    "ENST00000308385.6": ("DUSP6-002", "protein_coding"),
    "ENST00000548755.1": ("DUSP6-003", "protein_coding"),
    "ENST00000547140.1": ("DUSP6-004", "processed_transcript"),
    "ENST00000547291.1": ("DUSP6-005", "protein_coding"),
}
SAMPLES = {
    # suffix (including barcode/lane), compressed bytes from GEO HEAD, GEO SOFT metadata SHA.
    4614844: ("02_RNA_PBS_24_S14_L007", 6386660, "bc17403447f65c10524ee53fbadf503572aaabc2fa70b3249b0013a4023cc8d3"),
    4614845: ("03_RNA_PBS_24_S9_L006", 6401510, "ead52283549d074b73119f0795cd4038a5da153fd939a04a316527b07d5d9ba3"),
    4614846: ("04_RNA_PBS_24_5nM_S25_L007", 6371197, "a99ace178241fe56f21c9a88603bd6637325f78d0812334180829ce93d4ec226"),
    4614880: ("02_RNA_EGF_24_5nM_S18_L005", 6366297, "8d46808403797cb672e7df3c21dd2fbeda79ae111483b77f132cee81ad73e536"),
    4614881: ("03_RNA_EGF_24_S15_L007", 6354728, "5b7194d49c93523843a1ea5c23695b5dd694bbeeebfb12356ec0a096c3292f4e"),
    4614882: ("04_RNA_EGF_24_S1_L004", 6374539, "4730d67569b7257c67188d593ec87723481b1e64c42878400e1fc2c6a83a857f"),
    4614883: ("01_RNA_EGF_24_S18_L008", 6599511, "6e1c721a698de8c80baa3e002336651f412c4264e91a450ff3be041710dba020"),
}
GENES_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV24.txt.gz"
GENES_SHA = "1613d2e634caf7cd02fd726c0c8a2d1717e53d562963de132a8f5fbd7ed5085e"
FORECAST_SHA = "5039252a85881bd45917f2e7aa81664eeabd718aaa0063ed48c44e45d9d05380"
# Public methods identify GPL16791, poly(A) RNA and GENCODE v24, GRCh38.p5.
# The per-library GEO filenames independently expose two ambiguous '5nM' tags.
COHORTS = {"primary": ([4614844, 4614845], [4614881, 4614882, 4614883]),
           "all_nominal": ([4614844, 4614845, 4614846], [4614880, 4614881, 4614882, 4614883])}


def need(value, message):
    if not value:
        raise ValueError(message)


def digest(body):
    return hashlib.sha256(body).hexdigest()


def get(url, cap):
    with urllib.request.urlopen(url, timeout=20) as response:
        need(response.geturl() == url and response.status == 200, "source response")
        body = response.read(cap + 1)
    need(0 < len(body) <= cap, "source exceeded byte cap")
    return body


def sample_url(gsm):
    suffix = SAMPLES[gsm][0]
    return (f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4614nnn/GSM{gsm}/suppl/"
            f"GSM{gsm}_RNA171220LH_{suffix}_abundance.tsv.gz")


def verify_sources():
    # Validate ALL metadata against the pre-target snapshot before opening any
    # abundance file. Genome-wide annotation is an independent ID dictionary.
    archive = get(GENES_URL, 4443938)
    need(digest(archive) == GENES_SHA, "GENCODE v24 attributes SHA")
    observed = {}
    with gzip.GzipFile(fileobj=io.BytesIO(archive)) as attr:
        for line in attr:
            fields = line.decode().rstrip("\n").split("\t")
            if fields[0].partition(".")[0] == GENE.partition(".")[0] or fields[1] == "DUSP6":
                need(fields[0] == GENE and fields[1] == "DUSP6" and fields[4] not in observed,
                     "annotation gene identity or duplication")
                observed[fields[4]] = (fields[5], fields[6])
    need(observed == TRANSCRIPTS, "all annotated DUSP6 transcripts")
    for gsm, (suffix, _, expected_sha) in SAMPLES.items():
        text = get(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM{gsm}&targ=self&form=text&view=brief", 16384)
        metadata = text.decode()
        need(digest(text) == expected_sha and "_table_begin" not in metadata.lower(), "GEO SOFT metadata")
        group = "EGF" if "_EGF_" in suffix else "PBS"
        dose = "10" if group == "EGF" else "0"
        tokens = ["!Sample_series_id = GSE152409", "!Sample_platform_id = GPL16791",
                  "!Sample_characteristics_ch1 = timepoint: 24 h",
                  "!Sample_characteristics_ch1 = treatment: " + group,
                  "!Sample_characteristics_ch1 = treatment concentration: " + dose + " ng/ml",
                  "GENCODE V24 (GRCh38.p5)", "Kallisto (v. 0.43.0)", "transcripts-per-million",
                  sample_url(gsm).replace("https://", "ftp://")]
        need(all(token in metadata for token in tokens), "GEO dose, time, assay or filename mismatch")


def sum_target(compressed):
    # The header and transcript identities are inspected; off-target TPM and
    # all length/count columns remain unused. The decompressed bytes never persist.
    seen = {}
    skipped = 0
    expanded = 0
    transcript_bases = {x.partition(".")[0] for x in TRANSCRIPTS}
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        header = stream.readline(256)
        need(header.rstrip(b"\r\n") == b"target_id\tlength\teff_length\test_counts\ttpm", "Kallisto header")
        expanded += len(header)
        for line in stream:
            expanded += len(line)
            need(expanded <= 80 * 1024**2 and len(line) <= 4096, "expanded abundance cap")
            fields = line.rstrip(b"\r\n").split(b"\t")
            need(len(fields) == 5, "malformed abundance row")
            parts = fields[0].decode("ascii").split("|")
            tx = parts[0]
            gene_base = parts[1].partition(".")[0] if len(parts) > 1 else None
            selected = (tx.partition(".")[0] in transcript_bases or gene_base == GENE.partition(".")[0]
                        or "DUSP6" in parts)
            if not selected:
                skipped += 1
                continue
            need(tx in TRANSCRIPTS and tx not in seen, "transcript version, identity or duplicate")
            if len(parts) > 1:
                need(parts[1] == GENE and len(parts) >= 6 and parts[4] == TRANSCRIPTS[tx][0]
                     and parts[5] == "DUSP6", "embedded gene/transcript annotations")
            abundance = float(fields[4])
            need(math.isfinite(abundance) and abundance >= 0, "invalid DUSP6 TPM")
            seen[tx] = abundance
    need(set(seen) == set(TRANSCRIPTS), "incomplete DUSP6 transcript panel")
    return {"DUSP6_sum_TPM": math.fsum(seen.values()), "transcript_TPM": seen,
            "expanded_bytes": expanded, "other_transcript_quantities_skipped": skipped}


def contrasts(totals, prediction):
    scored = {}
    for label, (pbs, egf) in COHORTS.items():
        pbs_mean = statistics.fmean(totals[gsm] for gsm in pbs)
        egf_mean = statistics.fmean(totals[gsm] for gsm in egf)
        need(min(pbs_mean, egf_mean) > 0, "zero group mean; no pseudocount")
        observed = math.log2(egf_mean / pbs_mean)
        error = abs(observed - prediction)
        scored[label] = {"PBS": pbs, "EGF": egf, "PBS_mean_TPM": pbs_mean, "EGF_mean_TPM": egf_mean,
                         "fold": egf_mean / pbs_mean, "observed_log2": observed,
                         "model_absolute_error": error, "no_change_absolute_error": abs(observed),
                         "absolute_error_skill": abs(observed) - error}
    return scored


def run(seal, forecast_path):
    need(digest(Path(__file__).read_bytes()) == seal, "scoring code differs from pre-target seal")
    forecast = Path(forecast_path).read_bytes()
    need(digest(forecast) == FORECAST_SHA, "frozen blind forecast")
    prediction = json.loads(forecast)["log2_EGF_over_PBS"][1]
    verify_sources()
    libraries = {}
    for gsm, (suffix, length, metadata_sha) in SAMPLES.items():
        body = get(sample_url(gsm), length)
        need(len(body) == length, "sample length differs from HEAD")
        score = sum_target(body)
        libraries[gsm] = {**score, "url": sample_url(gsm), "gzip_bytes": length,
                          "gzip_sha256": digest(body), "GEO_SOFT_sha256": metadata_sha,
                          "ambiguous_5nM_filename": "5nM" in suffix}
        del body
    totals = {gsm: v["DUSP6_sum_TPM"] for gsm, v in libraries.items()}
    return {"scored": True, "study": "GSE152409", "locked_code_sha256": seal,
            "frozen_forecast_sha256": FORECAST_SHA, "forecast_log2": prediction,
            "annotation_url": GENES_URL, "annotation_sha256": GENES_SHA,
            "libraries": libraries, "contrasts": contrasts(totals, prediction),
            "units": "whole-cell poly(A) RNA transcript TPM sums; relative abundance",
            "inference": False, "parameter_fit": False}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", metavar="PRETARGET_RUNNER_SHA")
    ap.add_argument("--forecast")
    args = ap.parse_args()
    if args.run and args.forecast:
        try:
            report = run(args.run, args.forecast)
        except (OSError, ValueError, EOFError) as failure:
            print(json.dumps({"scored": False, "error": str(failure), "locked_code_sha256": args.run}))
            raise SystemExit(1)
        print(json.dumps(report, allow_nan=False, sort_keys=True))
    elif not args.run and not args.forecast:
        print(json.dumps({"pretarget_code_sha256": digest(Path(__file__).read_bytes()), "cohorts": COHORTS,
                          "annotation_sha256": GENES_SHA, "forecast_sha256": FORECAST_SHA}))
    else:
        ap.error("--run and --forecast must be supplied together")
