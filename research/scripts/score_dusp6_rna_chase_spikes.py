"""Compare DUSP6 exonic pulse–chase signal to two labeled standards, separately."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
HOST = "https://www.encodeproject.org"
LOCK_SHA = "0bfc796024ee0697c15a880b76e5cdf371023043b72e96d12b945015934dc50a"


def fractions(target, standard, mass):
    if not len(target) == len(standard) == len(mass) == 6:
        raise ValueError("six samples required")
    if any(not math.isfinite(x) or x <= 0 for x in [*standard, *mass, *target[:2]]):
        raise ValueError("positive standard, dose and time-zero target required")
    if any(not math.isfinite(x) or x < 0 for x in target):
        raise ValueError("invalid target count")
    signal = [t*m/s for t, m, s in zip(target, mass, standard)]
    means = [mean(signal[i:i+2]) for i in (0, 2, 4)]
    return [m/means[0] for m in means], [s/signal[i%2] for i, s in enumerate(signal)]


def depth_matches(count, bases, rpkm, depth):
    # ENCODE rounds both fractional counts and RPKM to five decimal places.
    if min(count, bases, rpkm, depth) <= 0:
        return False
    half_unit = 0.000005
    scale = 1e9/(bases*depth)
    return ((count-half_unit)*scale <= rpkm+half_unit
            and (count+half_unit)*scale >= rpkm-half_unit)


def metadata(path):
    req = urllib.request.Request(HOST+path+"?format=json", headers={"Accept":"application/json"})
    with urllib.request.urlopen(req, timeout=20) as response:
        body = response.read(1_000_001)
    if len(body) > 1_000_000:
        raise ValueError("metadata cap")
    return json.loads(body)


def main():
    lock_body = (ROOT/"models/dusp6_rna_chase_spike_forecast.json").read_bytes()
    if hashlib.sha256(lock_body).hexdigest() != LOCK_SHA:
        raise ValueError("forecast changed")
    lock = json.loads(lock_body)
    row_body = (ROOT/"results/dusp6_pten_chase_rows.tsv").read_bytes()
    if hashlib.sha256(row_body).hexdigest() != lock["genes_receipt_sha256"]:
        raise ValueError("target rows changed")
    rows = [r for r in csv.DictReader(io.StringIO(row_body.decode()), delimiter="\t")
            if r["gene"] == "ENSG00000139318.7/DUSP6"]
    if [(int(r["hour"]), int(r["rep"])) for r in rows] != [
            (h, rep) for h in lock["times_hours"] for rep in (1, 2)]:
        raise ValueError("incomplete sample set")
    assay = []
    fields = ["nMapUniq", *lock["standards"]]
    for i, r in enumerate(rows):
        bam = metadata("/files/"+lock["genome_alignments"][i]+"/")
        feature = metadata("/files/"+r["file"]+"/")
        for f in [bam, feature]:
            if (f["status"] != "released" or f["assembly"] != "GRCh38" or
                    f["dataset"] != "/experiments/"+lock["experiments"][i//2]+"/" or
                    f["biological_replicates"] != [int(r["rep"])]):
                raise ValueError("library or release mismatch")
        if (bam["mapped_read_length"], bam["mapped_run_type"], bam["output_type"],
                feature["output_type"]) != (151, "paired-ended", "unfiltered alignments",
                                            "genic features quantifications"):
            raise ValueError("assay or sequencing layout differs")
        qm, = [v for v in bam["quality_metrics"] if "BruLibraryQualityMetric" in v["@type"]]
        qc = metadata(qm["@id"])
        if qc["status"] != "released" or bam["@id"] not in qc["quality_metric_of"]:
            raise ValueError("unlinked quality record")
        if any(type(qc.get(k)) is not int or qc[k] <= 0 for k in fields):
            raise ValueError("missing/nonpositive count")
        assay.append({"hour": int(r["hour"]), "rep": int(r["rep"]), "feature": r["file"],
                      "bam": bam["accession"], "qc": qc["uuid"],
                      "spike_ng_each": lock["standards_ng_each_by_hour"][i//2],
                      "target_fractional_count": float(r["pseudocount"]),
                      **{k: qc[k] for k in fields}})
    compatible = [factor for factor in (1, 2) if all(depth_matches(
        a["target_fractional_count"], int(r["effective_bases"]), float(r["RPKM"]),
        factor*a["nMapUniq"]) for a, r in zip(assay, rows))]
    outcome = {"forecast_sha256": LOCK_SHA, "samples": assay, "common_depth_factors": compatible}
    if len(compatible) == 1:
        for key in lock["standards"]:
            primary, per_rep = fractions([a["target_fractional_count"] for a in assay],
                                         [a[key] for a in assay], [a["spike_ng_each"] for a in assay])
            outcome[key] = {"fraction_of_time_zero": primary, "replicate_relative": per_rep}
    else:
        outcome["status"] = "Human library denominator unresolved; quantitative agreement unscored."
    return outcome


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, allow_nan=False))
