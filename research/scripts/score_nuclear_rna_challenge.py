"""Freeze and score each model's matched-control exonic RNA proxy in E-MTAB-5370."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from score_broad_rna_transfer import count_factors
from zeisel_precursor import MISSES, ROOT

RUNS = [f"ERR{i}" for i in range(1781671, 1781677)]
COUNTS = "E-MTAB-5370.raw-counts.tsv"
DESIGN = "E-MTAB-5370.atlas-design.tsv"
SOURCE_SHA = {COUNTS: "e9147e8de95887b73832311b7676d743400bf3140c7d8e349d63818d0713e3b9",
              DESIGN: "5aead5e8b52b86abcd95b535081a464f5e5aec4f7c3fdeb23a9542557375add5"}
REGISTER = ROOT/"results/flat90_external_registration.json.gz"
SEAL = ROOT/"results/flat90_nuclear_challenge_freeze.json"
SCORE = ROOT/"results/flat90_nuclear_challenge_score.json.gz"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observed_contrast(counts, factors, omitted=()):
    normalized = [c/f for c, f in zip(counts, factors)]
    # Sorted ERR accessions alternate untreated and EGF libraries. No pair linkage is assumed.
    groups = [mean(normalized[i] for i in range(offset, 6, 2) if i not in omitted)
              for offset in (0, 1)]
    return math.log2(groups[1]/groups[0]) if min(groups) > 0 else None


def forecast_log(document, genes):
    if (document["series"], document["minutes"], document["withdrawal_h"], document["dose_nM"],
        document["reference"]) != ("E-MTAB-5370", [0, 30], 48, 3.12, "time-matched vehicle"):
        raise ValueError("Wrong forecast condition or reference")
    if set(document["genes"]) != set(genes):
        raise ValueError("Incomplete forecast roster")
    forecasts = {}
    for gene, row in document["genes"].items():
        fold = row["mature_fold"]
        if len(fold) != 2 or fold[0] != 1 or not math.isfinite(fold[1]) or fold[1] <= 0:
            raise ValueError(f"Invalid stock forecast for {gene}")
        forecasts[gene] = math.log2(fold[1])
    return forecasts


def score_group(observed, arms, genes):
    panel = [g for g in genes if observed.get(g) is not None]
    output = {}
    for name, forecast in arms.items():
        losses = [abs(observed[g]-forecast[g]) for g in panel]
        gains = [abs(observed[g])-loss for g, loss in zip(panel, losses)]
        output[name] = dict(n=len(panel), mae=mean(losses) if panel else None,
                            gain_vs_constant=mean(gains) if panel else None,
                            won=sum(v > 0 for v in gains), tied=sum(v == 0 for v in gains))
    return output


def count_matrix(raw):
    with (raw/DESIGN).open() as stream:
        design = {r["Run"]: r for r in csv.DictReader(stream, delimiter="\t")}
    if sorted(design) != RUNS:
        raise ValueError("Unexpected Atlas design")
    for i, run in enumerate(RUNS):
        row = design[run]
        condition = "epidermal growth factor 20 nanogram per milliliter" if i % 2 else "none"
        if row["Factor Value[compound]"] != condition or row["Sample Characteristic[cell line]"] != "MCF10A":
            raise ValueError("Atlas design does not match the registered groups")
    rows = {}
    with (raw/COUNTS).open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        if header[:2] != ["Gene ID", "Gene Name"] or sorted(header[2:]) != RUNS:
            raise ValueError("Count table and registration disagree")
        idx = [header.index(run) for run in RUNS]
        for row in reader:
            stable_id = row[0].split(".")[0]
            if not stable_id.startswith("ENSG") or stable_id in rows or len(row) != len(header):
                raise ValueError(f"Invalid or duplicate stable ID: {stable_id}")
            if not all(row[j].isascii() and row[j].isdigit() for j in idx):
                raise ValueError(f"Invalid integer count for {stable_id}")
            rows[stable_id] = [int(row[j]) for j in idx]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--arm", action="append", required=True, help="label=path to signed forecast")
    args = parser.parse_args()
    for name, checksum in SOURCE_SHA.items():
        if digest(args.raw/name) != checksum:
            raise ValueError(f"Source mismatch for {name}")
    roster = json.loads(gzip.decompress(REGISTER.read_bytes()))["genes"]
    ids = {g: row["id"] for g, row in roster.items() if not row["quarantine"]}
    arms = {"constant": {g: 0. for g in ids}}
    hashes = {}
    for arg in args.arm:
        name, path = arg.split("=", 1)
        if name in arms:
            raise ValueError(f"Duplicate arm {name}")
        source = Path(path)
        arms[name] = forecast_log(json.loads(gzip.decompress(source.read_bytes())), ids)
        hashes[name] = digest(source)
    freeze = dict(series="E-MTAB-5370", endpoint="nuclear exonic RNA, 30 min EGF versus untreated",
                  source_sha256=SOURCE_SHA, forecasts_sha256=hashes, registration_sha256=digest(REGISTER),
                  scorer_sha256=digest(Path(__file__)), primary="minimum 10 reads in every library",
                  size_factors="median of log ratios over all genes positive in all six libraries",
                  libraries=RUNS, target_ids=ids, double_misses=MISSES,
                  sensitivity="positive group means; total-library factors; all nine cross-arm leave-two-out contrasts")
    if args.action == "freeze":
        if SEAL.exists() and json.loads(SEAL.read_text()) != freeze:
            raise ValueError("Conflicting existing freeze")
        SEAL.write_text(json.dumps(freeze, indent=2, sort_keys=True)+"\n")
        return
    if json.loads(SEAL.read_text()) != freeze:
        raise ValueError("Forecasts, scorer or registration changed after freeze")
    rows = count_matrix(args.raw)
    factors, n = count_factors(rows.values())
    totals = [sum(x) for x in zip(*rows.values())]
    observed = {g: observed_contrast(rows[stable], factors) if stable in rows else None
                for g, stable in ids.items()}
    primary = [g for g, stable in ids.items() if stable in rows and min(rows[stable]) >= 10]
    genes = {g: dict(stable_id=stable, counts=rows.get(stable), observed_log2=observed[g],
                     primary=g in primary, forecast_log2={name: f[g] for name, f in arms.items()})
             for g, stable in ids.items()}
    groups = {"primary": primary, "double_misses": [g for g in MISSES if g in primary],
              "positive_means": list(ids)}
    sensitivities = {"total_library": {g: observed_contrast(rows[ids[g]], totals) for g in primary}}
    for ctrl in range(0, 6, 2):
        for egf in range(1, 6, 2):
            sensitivities[f"omit_{RUNS[ctrl]}_{RUNS[egf]}"] = {
                g: observed_contrast(rows[ids[g]], factors, (ctrl, egf)) for g in primary}
    output = dict(genes=genes, size_factors=factors, reference_genes=n, freeze_sha256=digest(SEAL),
                  groups={group: score_group(observed, arms, panel) for group, panel in groups.items()},
                  sensitivity={variant: {group: score_group(obs, arms, groups[group])
                                          for group in ("primary", "double_misses")}
                               for variant, obs in sensitivities.items()})
    SCORE.write_bytes(gzip.compress(json.dumps(output, sort_keys=True, allow_nan=False).encode(), mtime=0))
    print(json.dumps(output["groups"]))


if __name__ == "__main__":
    main()
