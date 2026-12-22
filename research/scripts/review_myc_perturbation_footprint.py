"""Test late EGF MYC-target RNA responses using an independent controlled MCF10A donor."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from score_flat90_transfer import RESULTS, read_json, require, save, sha


DONORS = {
    "GSE181968_MYC_08-25-20_gene_count_matrix.csv.gz": "3d7155a91e4d22f33e874ef7a98b0a0df2acfabd5b4289d644dd13c062d8fe09",
    "GSE106502_RNAseq_10A_counts.txt.gz": "d4f95939c1edaf0721f1b906016d3c67d8eec353bb6fedb7e8ad2ba8d01d73b8",
}
MYC = "ENSG00000136997"


def median_ratio(frame):
    """The geometric mean uses only genes with nonzero counts in every enrolled library."""
    positive = frame[(frame > 0).all(axis=1)]
    require(len(positive) > 0, "No common positive genes")
    logs = np.log(positive)
    factors = np.exp(logs.sub(logs.mean(axis=1), axis=0).median(axis=0))
    return frame.div(factors, axis=1)


def donor_ranks(normalized):
    """Require the donor effect to recur after subtracting the parental response to 4-OHT."""
    effects = {}
    individual = []
    for hour in (8, 24):
        groups = [[f"{line}_{time}h_{rep}" for rep in (1, 2, 3)]
                  for line in ("MYCER", "MCF10A") for time in (hour, 0)]
        a, b, c, d = [normalized[cols].mean(axis=1) for cols in groups]
        effects[hour] = np.log2(a/b) - np.log2(c/d)
        for aa, bb, cc, dd in zip(*groups, strict=True):
            individual.append(np.log2(normalized[aa]/normalized[bb]) - np.log2(normalized[cc]/normalized[dd]))
    by_time, by_rep = pd.DataFrame(effects), pd.concat(individual, axis=1)
    ranking = {}
    for direction, sign in (("up", 1), ("down", -1)):
        magnitude = (sign*by_time).min(axis=1)[(sign*by_rep > 0).all(axis=1)]
        ranking[direction] = magnitude.drop(MYC, errors="ignore").sort_index().sort_values(
            ascending=False, kind="stable")
    return ranking


def contrast(frame, pairs, flips=None):
    flips = [0]*len(pairs) if flips is None else flips
    ordered = [pair[::-1] if flip else pair for pair, flip in zip(pairs, flips, strict=True)]
    pbs, egf = zip(*ordered)
    return np.log2(frame[list(egf)].mean(axis=1) / frame[list(pbs)].mean(axis=1))


def score(folds, panel):
    m = {arm:float(folds.loc[genes].median()) for arm, genes in panel.items()}
    require(all(len(genes) and np.isfinite(folds.loc[genes]).all() for genes in panel.values()), "Invalid panel")
    return {**m, "score":(m["up"]-m["down"])/2}


def expression_controls(panel, baseline, excluded):
    """Match in identifier order using pooled vehicle abundance only, excluding every donor target."""
    available = baseline.drop(list(excluded), errors="ignore").sort_index()
    matched = {}
    for gene in sorted([*panel["up"], *panel["down"]]):
        nearest = (available - baseline[gene]).abs().idxmin()
        matched[gene] = nearest
        available = available.drop(nearest)
    return matched


def quantify(path):
    transcripts = pd.read_csv(path, sep="\t", usecols=["target_id","tpm","est_counts"])
    parts = transcripts.pop("target_id").str.split("|", regex=False)
    # PAR_Y carries a suffix after the version, and must not collapse onto the X identifier.
    identifiers = parts.str[1]
    usable = identifiers.str.fullmatch(r"ENSG[0-9]+\.[0-9]+")
    gene = identifiers[usable].str.split(".", regex=False).str[0]
    names = parts[usable].str[5].groupby(gene).agg(set)
    symbols = {g:next(iter(value)) for g,value in names.items() if len(value) == 1}
    return transcripts.loc[usable].groupby(gene).sum(), symbols


def verified(path, checksum):
    require(sha(path)==checksum, f"Input identity changed: {path}")
    return path


def read_donors(donors):
    donor_file, stable_file = [verified(donors/name, digest) for name,digest in DONORS.items()]
    donor = pd.read_csv(donor_file, index_col=0)
    donor = donor.loc[donor.index.str.fullmatch(r"ENSG[0-9]+\.[0-9]+")]
    donor.index = donor.index.str.split(".", regex=False).str[0]
    require(donor.index.is_unique, "Ambiguous donor gene IDs")
    cols = [f"{line}_{hour}h_{rep}" for line in ("MYCER", "MCF10A")
            for hour in (0,8,24) for rep in (1,2,3)]
    counts = donor[cols]
    ranks = donor_ranks(median_ratio(counts).loc[(counts >= 20).all(axis=1)])
    require(min(map(len,ranks.values())) >= 100, "Insufficient reproducible donor targets")
    stable = pd.read_csv(stable_file, sep="\t", index_col=0)
    stable = stable.loc[~stable.index.duplicated(keep=False), ["MCF10A_Babe","MCF10A_Gabe","MCF10A_Babe.cMyc"]]
    stable = median_ratio(stable).loc[(stable >= 20).all(axis=1)]
    return ranks, stable, int((counts >= 20).all(axis=1).sum())


def read_receivers(gross_dir, mclean_dir, previous):
    hashes = {}
    prior_hashes = previous["inputs_sha256"]
    frames, depths, pairs = {}, {}, {"Gross":[], "McLean":[]}
    identity = None
    for block, letter in enumerate("ABC",1):
        for study in pairs:
            names = []
            for arm in ("PBS","EGF"):
                if study == "Gross":
                    gsm = "GSM"+previous["Gross_libraries"][arm+letter]
                    filename, = [k for k in prior_hashes if k.startswith(gsm+"_")]
                    path = gross_dir / filename
                else:
                    row, = [r for r in previous["McLean_samples"] if r["group"]==arm and r["replicate"]==block]
                    gsm = row["GSM"]
                    filename = gsm+"/abundance.tsv.gz"
                    path = mclean_dir / filename
                hashes[filename] = prior_hashes[filename]
                values, decoded = quantify(verified(path, hashes[filename]))
                if identity is None:
                    identity = decoded
                require(identity == decoded, "Gene identities differ across common v24 Kallisto libraries")
                frames[gsm], depths[gsm] = values["tpm"], values["est_counts"]
                names.append(gsm)
            pairs[study].append(names)
    expression, depth = pd.DataFrame(frames), pd.DataFrame(depths)
    eligible = expression.loc[(expression >= 1).all(axis=1) & (depth >= 20).all(axis=1)]
    return eligible, identity, pairs, hashes


def review(donors, gross_dir, mclean_dir, mclean_count_path):
    previous = read_json(RESULTS/"myc_paired_rna_protein_scale.json.gz")
    hashes = dict(DONORS)
    prior_hashes = previous["inputs_sha256"]
    ranks, stable, donor_eligible = read_donors(donors)
    eligible, identity, pairs, source_hashes = read_receivers(gross_dir, mclean_dir, previous)
    hashes.update(source_hashes)
    baseline = np.log2(eligible[[c for blocks in pairs.values() for c,_ in blocks]]).mean(axis=1)
    fold = {s:contrast(eligible,blocks) for s,blocks in pairs.items()}
    result = {"pairs":pairs, "hashes": hashes, "donor_eligible":donor_eligible,
              "donor_ranks":{a:v.iloc[:100].to_dict() for a,v in ranks.items()},
              "receiver_eligible":len(eligible), "panels":{}}
    names = pd.Series(identity)
    unique = names[~names.duplicated(keep=False)]
    other_ids = set().union(*(set(v.index[:100]) for v in ranks.values()))
    count_name = "mclean-counts.csv.gz"
    hashes[count_name] = prior_hashes[count_name]
    original = pd.read_csv(verified(mclean_count_path,hashes[count_name]),index_col="ensembl_gene_id")
    raw_keys = {r["column"]:r["GSM"] for r in previous["McLean_samples"]}
    original = original.loc[~original.index.duplicated(keep=False),list(raw_keys)].rename(columns=raw_keys)
    original_folds = contrast(median_ratio(original).loc[(original > 0).all(axis=1)],pairs["McLean"])
    for n in (25,50,100):
        selected = {a:v.index[:n].tolist() for a,v in ranks.items()}
        panel = {a:[g for g in genes if g in eligible.index] for a,genes in selected.items()}
        targets = [*panel["up"], *panel["down"]]
        mapping = expression_controls(panel, baseline, other_ids | {MYC})
        controls = {a:[mapping[g] for g in genes] for a,genes in panel.items()}
        stable_symbols = {a:[unique[g] for g in genes if g in unique and unique[g] in stable.index]
                          for a,genes in selected.items()}
        main = {s:score(f,panel) for s,f in fold.items()}
        control_scores = {s:score(f,controls) for s,f in fold.items()}
        adjusted = {s:score(f.loc[targets]-pd.Series({g:f[mapping[g]] for g in targets}),panel)
                    for s,f in fold.items()}
        record = dict(panel=panel, symbols={g:identity.get(g) for g in targets},
            main=main, stable_symbols=stable_symbols, stable_MYC={c:score(np.log2(stable["MCF10A_Babe.cMyc"]/stable[c]), stable_symbols)
            for c in ("MCF10A_Babe","MCF10A_Gabe")}, control_mapping=mapping, controls=control_scores,
            target_minus_matched=adjusted,
            per_block={s:[score(contrast(eligible,[pair]),panel) for pair in blocks] for s,blocks in pairs.items()},
            original_McLean_counts=score(original_folds,{a:[g for g in genes if g in original_folds.index] for a,genes in panel.items()}))
        omitted = {s:[score(contrast(eligible, blocks[:i]+blocks[i+1:]),panel)["score"] for i in range(3)]
                   for s,blocks in pairs.items()}
        record["leave_one_pair_out"] = omitted
        record["leave_pair_from_each_differences"] = [g-m for g,m in product(omitted["Gross"],omitted["McLean"])]
        flips = {s:[score(contrast(eligible,blocks,flags),panel)["score"] for flags in product((0,1),repeat=3)]
                 for s,blocks in pairs.items()}
        delta = main["Gross"]["score"] - main["McLean"]["score"]
        record["paired_flip_differences"] = [g-m for g,m in product(flips["Gross"], flips["McLean"])]
        record["two_sided_joint_sharp_null_fraction"] = sum(abs(x)>=abs(delta)-1e-12 for x in record["paired_flip_differences"])/64
        result["panels"][n] = record
    result["independent_classic_targets"] = {symbol:{s:float(f.loc[unique[unique==symbol].index.item()]) for s,f in fold.items()}
                                              for symbol in ("NCL","HSPD1","DDX18")}
    result["primary_gene_log2"] = {s:values.loc[[g for genes in result["panels"][50]["panel"].values()
                                                  for g in genes]].to_dict() for s,values in fold.items()}
    result["script_sha256"] = sha(Path(__file__))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("donors","gross","mclean_kallisto","mclean_counts","output"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    save(args.output, review(args.donors,args.gross,args.mclean_kallisto,args.mclean_counts))
