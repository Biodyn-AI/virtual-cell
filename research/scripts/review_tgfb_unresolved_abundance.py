"""Audit cross-platform expression support for the three RNAs with no recurring forecast win."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from score_flat90_transfer import REG, RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import geo_design
from score_tgfb_smad_rna import normalize_counts

GENES = ("DIABLO", "PRKCB", "RASGRP3")
HOURS = (0, 48, 72)


def cell_support(counts, library_total):
    counts = np.asarray(counts, dtype=int)
    require(len(counts) > 0 and counts.min() >= 0 and library_total > 0, "Invalid single-cell UMI counts")
    return dict(cells=len(counts), detected_cells=int((counts > 0).sum()), at_least_two_UMI=int((counts >= 2).sum()),
                UMI=int(counts.sum()), per_10000_UMI=10000 * float(counts.sum()) / library_total)


def read_bulk(path, by_id, columns, offset=0, array=False):
    records, matrix = {}, []
    with gzip.open(path, "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if array:
            for fields in reader:
                if fields == ["!series_matrix_table_begin"]:
                    break
        header = next(reader)
        ix = [header.index(name) + offset for name in columns]
        for fields in reader:
            if fields == ["!series_matrix_table_end"]:
                break
            gene = by_id.get(fields[0].split(".")[0])
            if gene:
                require(gene not in records, "Ambiguous gene-to-feature assignment")
                records[gene] = len(matrix)
            matrix.append([float(fields[j]) if array else int(fields[j]) for j in ix])
    return np.asarray(matrix), records


def review(directory):
    original = read_json(REG)["genes"]
    aliases = read_json(RESULTS / "flat90_protocol_challenge_registration.json.gz")["identity"]
    ids = {g: dict(ensembl=original[g]["id"], hgnc=original[g]["hgnc_id"], **aliases[g]) for g in GENES}
    matrices = {"Freiburg": "freiburg-raw.gz", "Iowa": "iowa-NCBI-raw-counts.gz", "Freiburg_NCBI": "freiburg-NCBI-raw.gz",
                "Boston_array": "GSE193985_series_matrix.txt.gz", "Boston_scRNA": "GSE200981_scRNAseq_processed.tsv.gz"}
    digests = {k: sha(directory / v) for k, v in matrices.items()}
    require(digests == {"Freiburg":"0816bdf04655e50033932c42d56c76e82b6f5d4232db996479b03a6fb40e6ec2",
                        "Freiburg_NCBI":"0a90c6c06779cd9d8211f5bd90f34f8b2abc135541cab10b2b650436e504fa87",
                        "Iowa":"32a29c1dbf3375c0ca91a09312e1f283e4250eaad703670163abb551242a9ee2",
                        "Boston_array":"12fdccfbcae5b2de688126402141357bc3ca204619ba55ab2ea49616816c95a0",
                        "Boston_scRNA":"de6e971ffd4f4d5a99521e6ada61295b3ed38115a57b8d4f79109bf18c6a2365"},
            "Changed input assay")
    prior = read_json(RESULTS / "tgfb_smad_freiburg_rna.json.gz")["samples"]
    fcols = [next(n for n, x in prior.items() if x["minute"] == 60*h and x["block"] == r)
             for h in HOURS for r in (1, 2)]
    def titles(study):
        design = geo_design(directory / f"{study}_series_matrix.txt.gz")
        return dict(zip(design["!Sample_title"][0], design["!Sample_geo_accession"][0], strict=True))
    iowa = titles("GSE74377")
    icols = [iowa[f"MCF10A/Mock-{arm} rep{r}"] for arm in ("NC", "TGFβ1-48hr", "TGFβ1-72hr") for r in (1, 2)]
    populations = {}
    for study, columns, key, shift in (("Freiburg", fcols, "ensembl", 1),
                                      ("Freiburg_NCBI", [prior[n]["gsm"] for n in fcols], "entrez_id", 0),
                                      ("Iowa", icols, "entrez_id", 0)):
        rows, indices = read_bulk(directory / matrices[study], {v[key]: g for g, v in ids.items()}, columns, shift)
        require(indices and (study == "Freiburg" or set(indices) == set(GENES)), "Missing NCBI counts")
        normalized, factors = normalize_counts(rows, "median_ratio")
        genes = {}
        for gene, i in indices.items():
            raw = rows[i]
            logged = np.log2(normalized[i] + .5)
            genes[gene] = dict(raw=raw.tolist(), baseline_10_reads_both=bool(min(raw[:2]) >= 10),
                               paired_log2={h: (logged[j:j+2] - logged[:2]).tolist() for h, j in ((48,2),(72,4))},
                               CPM=(raw * 1e6 / rows.sum(axis=0)).tolist())
        populations[study] = dict(columns=columns, genes=genes, factors=factors.tolist(),
                                  absent_rows=sorted(set(GENES)-set(indices)))
    boston = titles("GSE193985")
    bcols = [boston[n] for n in ("Untreated_Control", "TGF_day_2", "TGF_day_3")]
    array, index = read_bulk(directory / matrices["Boston_array"], {v["entrez_id"]+"_at":g for g,v in ids.items()},
                             bcols, array=True)
    populations["Boston_array"] = dict(columns=bcols, unique_probe_rows={g:dict(log2_RMA=array[i].tolist(),
        transcriptome_percentile=(100*np.mean(array <= array[i], axis=0)).tolist()) for g,i in index.items()})
    # This companion experiment has no 48-hour library. Restrict data access to untreated and 72-hour cells.
    single_design = geo_design(directory / "GSE200981_series_matrix.txt.gz")
    desc = single_design["!Sample_description"][0]
    desc_by_title = dict(zip(single_design["!Sample_title"][0], desc, strict=True))
    tags = {h: desc_by_title[n+" [scRNA-seq]"] for h,n in ((0,"Untreated_Control"), (72,"TGF_day_3"))}
    known = {s:g for g,v in ids.items() for s in v["accepted_symbols"]}
    cells, totals, selected = {}, {}, {}
    with gzip.open(directory / matrices["Boston_scRNA"], "rt") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader)
        for h, tag in tags.items():
            columns = [j for j,n in enumerate(header) if n.endswith("_"+tag)]
            require(columns and len(set(header[j] for j in columns)) == len(columns), "Ambiguous single-cell columns")
            cells[h], totals[h], selected[h] = columns, 0, {}
        for row in reader:
            gene = known.get(row[0])
            for h, columns in cells.items():
                values = [int(row[j]) for j in columns]
                totals[h] += sum(values)
                if gene:
                    require(gene not in selected[h], "Multiple named-gene rows map to this target")
                    selected[h][gene] = values
    populations["Boston_scRNA"] = {h: dict(tag=tags[h], cells=len(cells[h]), library_UMI=totals[h],
        genes={g:cell_support(v, totals[h]) for g,v in selected[h].items()}, absent_rows=sorted(set(GENES)-set(selected[h])))
        for h in tags}
    return dict(identities=ids, assays=populations, source_sha256=digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    save(RESULTS / "tgfb_unresolved_abundance.json.gz", review(parser.parse_args().directory))
