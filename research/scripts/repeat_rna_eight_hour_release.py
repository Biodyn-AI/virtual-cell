"""Seal three-clock forecasts before decoding the original eight-hour RNA measurements."""

import argparse
import csv
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np

from repeat_bulk_rna_observations import fractions
from repeat_bulk_rna_release import WEIGHTS, append_bank, summaries
from repeat_bulk_rna_score import score
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_public import save_bank
from repeat_erk_pulse_source import digest
from repeat_rna_eight_hour import MODES, NOMINEE, SETS, fit_rows

REGISTRATION = "d11905221c28928cc9f2239107658bf182930cdc0ac1a828a91b6baef736d9ae"
SITES = ("Melbourne", "SanDiego")


def roster(kind):
    if kind == "public":
        return {f"{s}/public/{e}/{m}/{k}" for s, m, e in product(SETS, MODES, WEIGHTS)
                for k in summaries(e)}
    learners = {"conventional": ("linear", "ridge", "nearest", "extra_trees", "forest",
                                 "hist_absolute_error", "hist_squared_error", "equal_blend"),
                "boosted": ("catboost", "lightgbm", "xgboost")}[kind]
    names = {"/".join(key) for key in product(SETS, MODES, learners)}
    return names | {"constant/donor_median"} if kind == "conventional" else names


def seal(root, *, registration=REGISTRATION, sites=SITES):
    receipts = {}

    def read(name):
        receipts[name] = digest(root / name)
        with np.load(root / name) as bank:
            return dict(bank)

    registry = json.loads((root / "packet.json").read_text())
    packet_sha = digest(root / "packet.json")
    cohort = json.loads((root / "cohort.json").read_text())
    if (digest(root / "registration.json") != registration or registry["registration"] != registration
            or registry["cohort"] != digest(root / "cohort.json") or cohort["registration"] != registration):
        raise ValueError("Frozen cohort or registration differs")
    train, query = (read("inputs/" + tag + ".npz") for tag in ("train", "query"))
    if any(registry[tag] != receipts["inputs/" + tag + ".npz"] for tag in ("train", "query")):
        raise ValueError("Frozen numerical inputs differ")
    ids = query["ids"]
    genes = query["genes"][query["site"] == sites[0]].tolist()
    if (ids.tolist() != [s + "/" + g for s in sites for g in genes]
            or len(genes) != len(set(genes)) or len(genes) != cohort["common_enrolled"]):
        raise ValueError("Laboratory gene enrollment differs")
    physical = read("parts/physical.npz")
    if len(physical["names"]) != 82 or registry["physical"] != receipts["parts/physical.npz"]:
        raise ValueError("Incomplete physical bank")
    merged = {}
    append_bank(merged, ids, np.ones(len(ids), bool), physical, set(physical["names"]))
    for fold in range(4):
        fit, take = fit_rows(train, query, fold)
        for kind in ("conventional", "boosted"):
            append_bank(merged, ids, take, read(f"parts/{kind}_{fold}.npz"), roster(kind))
        for source, mode, engine in product(SETS, MODES, WEIGHTS):
            bank = read(f"public_parts/{engine}/{source}_{mode}_{fold}.npz")
            if (str(bank["packet"]) != packet_sha or str(bank["weight"]) != WEIGHTS[engine]
                    or not np.array_equal(bank["train_ids"], train["ids"][fit])):
                raise ValueError("Public estimator used a different checkpoint or training genes")
            names = {f"{source}/public/{engine}/{mode}/{k}" for k in summaries(engine)}
            append_bank(merged, ids, take, bank, names)
    if len(merged) != 209 or NOMINEE not in merged or any(not np.isfinite(v).all() for v in merged.values()):
        raise ValueError("Incomplete three-clock forecast field")
    dest = root / "all_forecasts.npz"
    save_bank(dest, ids, merged, registration=registration, packet=packet_sha)
    immutable(root / "forecast_seal.json", {"registration": registration, "packet": packet_sha,
              "nominee": NOMINEE, "methods": len(merged), "site_gene_pairs": len(ids),
              "forecasts": digest(dest), "inputs_and_banks": receipts, "release_code": digest(Path(__file__))})


def original_counts(source, site, genes, hour):
    """Align the author's count fields and physical replicates using an independent CSV reader."""
    if site not in SITES or hour not in (0, 2, 4, 8) or len(genes) != len(set(genes)):
        raise ValueError("Invalid site, time or gene enrollment")
    index = {g: i for i, g in enumerate(genes)}
    evidence = {}
    replicate_count = 2 if site == "Melbourne" else 3
    counts = np.full((len(genes), replicate_count, 2), -1, dtype=np.int64)
    if site == "Melbourne":
        for channel, suffix in enumerate(("Nascent", "Total")):
            path, = source.glob(f"GSE229304*ReadCounts_{suffix}.tsv.gz")
            evidence[path.name] = digest(path)
            if evidence[path.name] != json.loads(Path(str(path) + ".header.json").read_text())["sha256"]:
                raise ValueError("Melbourne source differs")
            with gzip.open(path, "rt") as stream:
                # Read only the registered time's columns, even though all times share a file.
                table = csv.reader(stream, delimiter="\t")
                header = next(table)
                key = header.index("gene_id")
                fields = [header.index(f"SLAM-K562-S2-T-{hour}-{r}") for r in (1, 2)]
                for row in table:
                    if row[key] in index:
                        i = index[row[key]]
                        if counts[i, 0, channel] >= 0:
                            raise ValueError("Repeated Melbourne gene")
                        counts[i, :, channel] = [int(row[j]) for j in fields]
    else:
        folder = source / ("eight_hour" if hour == 8 else "ucsd_control")
        if hour == 8:
            records = json.loads((folder / "inventory.json").read_text())["records"]
            chosen = [(r, int(r["accession"][-4:])-3668) for r in records
                      if r["accession"] in ("GSM8303669", "GSM8303670", "GSM8303671")]
        else:
            chosen = [(r, r["replicate"]) for r in json.loads((folder / "acquisition.json").read_text())
                      if r["hours"] == hour]
        if sorted(j for _, j in chosen) != [1, 2, 3]:
            raise ValueError("Incomplete San Diego physical libraries")
        for record, replicate in chosen:
            path = folder / record["url"].split("/")[-1]
            evidence[path.name] = digest(path)
            if evidence[path.name] != record["sha256"]:
                raise ValueError("San Diego source differs")
            with gzip.open(path, "rt") as stream:
                if ("v0.4.3" not in stream.readline()
                        or not stream.readline().strip().endswith("36b0cd069f10adee97ce2352b238d75f")):
                    raise ValueError("Changed original annotation or conversion caller")
                for row in csv.DictReader(stream, delimiter="\t"):
                    gene = row["Name"].split(".")[0]
                    if gene in index:
                        cell = counts[index[gene], replicate-1]
                        if cell[0] >= 0:
                            raise ValueError("Multiple intervals for enrolled San Diego gene")
                        cell[:] = int(row["TcReadCount"]), int(row["ReadCount"])
    fractions(counts)
    return counts, evidence


def open_measurements(root, source, archived):
    seal_path = root / "forecast_seal.json"
    frozen = json.loads(seal_path.read_text())
    if (digest(root / "registration.json") != REGISTRATION or frozen["registration"] != REGISTRATION
            or frozen["methods"] != 209 or frozen["nominee"] != NOMINEE
            or digest(root / "all_forecasts.npz") != frozen["forecasts"]
            or digest(archived / "forecast_seal.json") != digest(seal_path)
            or digest(archived / "all_forecasts.npz") != frozen["forecasts"]):
        raise ValueError("The complete verified archive must precede eight-hour decoding")
    with np.load(root / "all_forecasts.npz") as bank:
        ids = bank["ids"].tolist()
    genes = [v.split("/", 1)[1] for v in ids if v.startswith(SITES[0] + "/")]
    if ids != [s + "/" + g for s in SITES for g in genes]:
        raise ValueError("Archived enrollment differs between sites")
    dest = root / "held"
    dest.mkdir(exist_ok=True)
    for site in SITES:
        counts, raw = original_counts(source, site, genes, 8)
        path = dest / (site + ".npz")
        if path.exists():
            with np.load(path) as old:
                if (old["genes"].tolist() != genes or str(old["seal"]) != digest(seal_path)
                        or not np.array_equal(old["counts"], counts)):
                    raise ValueError("Existing read counts differ")
        else:
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, counts=counts, genes=np.asarray(genes), seal=digest(seal_path))
            tmp.replace(path)
        immutable(path.with_suffix(".json"), {"raw": raw, "held": digest(path), "seal": digest(seal_path),
                  "observed": int(np.isfinite(fractions(counts)).sum()), "physical_replicates": counts.shape[1]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "open", "score"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--archived", type=Path)
    args = cli.parse_args()
    if args.mode == "seal":
        seal(args.root)
    elif args.mode == "open":
        if args.source is None or args.archived is None:
            cli.error("Opening observations requires source and archived forecast paths")
        open_measurements(args.root, args.source, args.archived)
    else:
        score(args.root, registration=REGISTRATION, nominee=NOMINEE, seed=6801, alpha=.05/(68*69))
