"""Evaluate a frozen 24-hour OSM RNA response across bulk and hash-labeled cell experiments."""
import argparse
import csv
import gzip
import re
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.io import mmread

from forecast_osm_stat3_rna import FORECAST
from score_dusp6_gse282654 import HEADER
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import normalize_counts

SEAL = "9e8e588c091e40c4c1fa8ae7f11f116d0b02568a70e336e45457eedf46f5f9d4"
SINGLE = "GSM9219372_CEL230327LH_filtered_feature_"
INPUT_HASHES = {
    "mclean-counts.csv.gz": "6a50e3f9decd4ad292058b71e17f6735d473aa13a1af731518237e751cda384b",
    "adt.csv.gz": "1c6ce2260c7faf500930408362febad6cd2c8ea09b92afdc03757f22f2757479",
    SINGLE + "barcodes.tsv.gz": "256403a0c1f711bce4bebe929a7591d7f902f9546b1637ea6077bbddbbc79a92",
    SINGLE + "features.tsv.gz": "695bd195c5861de058b9a48f399561cd28dabd19c9079e61b52db811661b2cff",
    SINGLE + "matrix.mtx.gz": "80b78656b4b50ef944b58019c826bda662e8556d71bb279a2ae49fbc48905d0e",
}
BACKGROUND = {"PBS": "OSM", "EGF": "EGF_OSM", "TGFB": "OSM_TGFB", "EGF_TGFB": "OSM_TGFB_EGF"}


def compare(observed, forecast, against_egf=False):
    genes = {}
    for g, block_values in observed.items():
        actual = float(np.mean(block_values))
        gene = forecast["genes"][g]
        native = -gene["native_EGF_log2"] if against_egf else 0.
        predicted = {arm: native + fit["log2"][-2] for arm, fit in gene["fits"].items()}
        predicted.update(EGF_only=native, constant=0.)
        errors = {arm: abs(actual - value) for arm, value in predicted.items()}
        genes[g] = dict(observed=actual, blocks=block_values, predictions=predicted, errors=errors,
                        gain=errors["constant"] - errors["pSTAT3"])
    panels = {}
    for name, selected in (("all", sorted(genes)), ("historical", sorted(set(genes) & set(forecast["historical"])))):
        require(selected, "Empty comparison panel")
        err = {k: float(np.mean([genes[g]["errors"][k] for g in selected])) for k in genes[selected[0]]["errors"]}
        panels[name] = dict(n=len(selected), wins=[g for g in selected if genes[g]["gain"] > 1e-6],
                            gains_005=[g for g in selected if genes[g]["gain"] > .05], **err)
    return dict(genes=genes, panels=panels)


def bulk(directory, forecast):
    roster = {v["id"]: g for g, v in forecast["genes"].items()}
    rows, indices = [], {}
    with gzip.open(directory / "mclean-counts.csv.gz", "rt") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        require(header == HEADER, "Changed McLean physical library assignments")
        columns = {name: i for i, name in enumerate(header) if name.startswith("RNA") and "_CTRL_" not in name}
        samples = [re.fullmatch(r"RNA200630LH_([123])_(.+)_S\d+", name).groups() for name in columns]
        require(len(set(samples)) == len(samples) == 24, "Expected eight arms and three collection blocks")
        for row in reader:
            gene = roster.get(row[0])
            if gene:
                require(gene == row[1] and gene not in indices, "Unresolved McLean gene")
                indices[gene] = len(rows)
            rows.append([int(row[i]) for i in columns.values()])
    counts = np.array(rows)
    eligible = {g: i for g, i in indices.items() if min(counts[i, j] for j, (_, a) in enumerate(samples) if a == "PBS") >= 10}
    methods = {}
    for method in ("median_ratio", "CPM"):
        values, factors = normalize_counts(counts, method)
        abundance = np.log2(values + .5)
        checks = {}
        for control, dose in [*BACKGROUND.items(), ("EGF", "OSM")]:
            observed = {g: [float(abundance[i, samples.index((b, dose))] - abundance[i, samples.index((b, control))])
                             for b in "123"] for g, i in eligible.items()}
            against_egf = (control, dose) == ("EGF", "OSM")
            subsets = {}
            for n in (1, 2):
                for subset in combinations(range(3), n):
                    per = {g: [v[i] for i in subset] for g, v in observed.items()}
                    subsets["".join(str(i+1) for i in subset)] = compare(per, forecast, against_egf)["panels"]
            checks[dose + "_vs_" + control] = dict(**compare(observed, forecast, against_egf), subsets=subsets)
        methods[method] = dict(size_factors=factors.tolist(), comparisons=checks)
    return dict(columns=list(columns), methods=methods)


def assign_tags(tags, ratio):
    """Reject doublets, ties, and weak tags rather than forcing each cell to a treatment."""
    require(tags.ndim == 2 and tags.shape[0] >= 2 and ratio > 1 and tags.min() >= 0, "Invalid tag matrix")
    top_two = np.sort(tags, axis=0)[-2:]
    accepted = (top_two[1] >= 10) & (top_two[1] >= ratio * top_two[0])
    return np.where(accepted, tags.argmax(axis=0), -1)


def single_cell(directory, forecast, cell_line="shSCR"):
    require(cell_line in ("shSCR", "shHIF1A"), "Unregistered cell context")
    with gzip.open(directory / (SINGLE + "features.tsv.gz"), "rt") as stream:
        features = list(csv.reader(stream, delimiter="\t"))
    with gzip.open(directory / (SINGLE + "barcodes.tsv.gz"), "rt") as stream:
        barcodes = stream.read().splitlines()
    require(len(set(barcodes)) == len(barcodes), "Repeated cell barcode")
    with gzip.open(directory / "adt.csv.gz", "rt") as stream:
        # Feature IDs A0255–A0260 match the product codes in the publication's hashtag names.
        mapping = {}
        for row in csv.DictReader(stream):
            product = re.fullmatch(r"TotalSeq-A-(\d+)_\d+", row["name"])
            require(product and "A" + product[1] not in mapping, "Ambiguous antibody tag product")
            mapping["A" + product[1]] = row["condition"]
    id_to_gene = {v["id"]: g for g, v in forecast["genes"].items()}
    tag_rows, labels, targets, endogenous = [], [], {}, []
    for i, (identifier, symbol, kind) in enumerate(features):
        if kind == "Gene Expression":
            endogenous.append(i)
            gene = id_to_gene.get(identifier)
            if gene:
                require(gene == symbol and gene not in targets, "Unresolved single-cell gene identity")
                targets[gene] = i
        else:
            require(kind == "Antibody Capture" and identifier in mapping, "Unknown non-RNA feature")
            tag_rows.append(i)
            labels.append(mapping[identifier])
    require(len(set(labels)) == len(tag_rows) == len(mapping) == 6, "Incomplete treatment tag mapping")
    with gzip.open(directory / (SINGLE + "matrix.mtx.gz"), "rb") as stream:
        matrix = mmread(stream).tocsr()
    require(matrix.shape == (len(features), len(barcodes)) and matrix.data.min() > 0, "Matrix does not match barcode/feature files")
    tags = matrix[tag_rows].toarray()
    # One sparse matrix-vector multiplication sums each gene over an assigned group of cells.
    scores = {}
    for ratio in (2, 3, 5):
        assignments = assign_tags(tags, ratio)
        sizes = {label: int((assignments == i).sum()) for i, label in enumerate(labels)}
        counts = {a: matrix @ (assignments == labels.index(cell_line + "_" + a)).astype(np.int64) for a in ("OSM", "EGF")}
        totals = {a: int(v[endogenous].sum()) for a, v in counts.items()}
        mean_library = np.mean(list(totals.values()))
        scaled = {a: v * (mean_library / totals[a]) for a, v in counts.items()}
        observed = {g: [float(np.log2((scaled["OSM"][i] + .5) / (scaled["EGF"][i] + .5)))] for g, i in targets.items()
                    if min(v[i] for v in counts.values()) >= 10}
        totals_by_gene = {g: {a: int(v[targets[g]]) for a, v in counts.items()} for g in targets}
        scores[str(ratio)] = dict(assigned=sizes, no_call=int((assignments < 0).sum()), totals=totals,
                                  pseudobulk_counts=totals_by_gene, **compare(observed, forecast, True))
    return dict(n_barcodes=len(barcodes), scores=scores, assignments=labels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("experiment", choices=("bulk", "single"))
    args = cli.parse_args()
    require(sha(FORECAST) == SEAL, "Forecast changed after sealing")
    forecast = read_json(FORECAST)
    hashes = {k: v for k, v in INPUT_HASHES.items() if (args.experiment == "bulk") == (k == "mclean-counts.csv.gz")}
    require(all(sha(args.directory / k) == v for k, v in hashes.items()), "Changed receiving files")
    experiment = bulk if args.experiment == "bulk" else single_cell
    score = experiment(args.directory, forecast)
    save(RESULTS / f"osm_stat3_{args.experiment}_transfer.json.gz",
         dict(forecast_sha256=SEAL, input_sha256=hashes, **score))
