"""Bound a cross-assay MYC-per-cell interpretation with the published Gross DNA gate fractions."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import zipfile
from xml.etree import ElementTree

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def two_gate_ratio(high_exposed, high_reference, high_low_ratio):
    require(0 <= high_exposed <= 1 and 0 <= high_reference <= 1 and high_low_ratio >= 1, "Invalid two-gate mixture")
    return (1 + (high_low_ratio - 1)*high_exposed) / (1 + (high_low_ratio - 1)*high_reference)


def review(path):
    require(sha(path) == "a1055652224ba1f0e3f1df1e767637ae417ffb5544024131043d0907b133ca26", "Different IF workbook")
    source = RESULTS / "myc_conditioned_histone_peptides.json.gz"
    histones = read_json(source)["contrasts"]["24"]
    observations = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(path) as packed:
        strings = ["".join(r.itertext()) for r in ElementTree.fromstring(packed.read("xl/sharedStrings.xml"))]
        rows = iter(ElementTree.fromstring(packed.read("xl/worksheets/sheet1.xml")).findall(".//{*}row"))
        def values(row):
            return {c.get("r").rstrip("0123456789"): strings[int(c.findtext("{*}v"))] if c.get("t")=="s" else c.findtext("{*}v")
                    for c in row if c.findtext("{*}v") is not None}
        headers = values(next(rows))
        for row in rows:
            r = {headers[c]:v for c,v in values(row).items()}
            if r["experimentalTimePoint"] == "24" and r["ligand"] in ("TGFB","EGF","PBS"):
                key = r["collection"] + "_" + r["replicate"]
                observations[key][r["ligand"]].append(dict(well=r["WellIndex"], fraction=float(r["G2m_Proportion"]),
                                                          nuclei=int(r["Well_Cell_Count"])))
    output = {}
    for numerator, denominator, label in (("TGFB","EGF","egf_tgf_vs_egf"),("EGF","PBS","egf_vs_pbs")):
        assay = histones[label]["scores"]["primary"]
        center = assay["gene_vs_histone"]["MYC_over_histone_fold"]
        records = {}
        for block, values in sorted(observations.items()):
            if not (values[numerator] and values[denominator]):
                continue
            p, q = [median(w["fraction"] for w in values[arm]) for arm in (numerator,denominator)]
            ratio = two_gate_ratio(p,q,2.)
            records[block] = dict(upper_fractions=[p,q],IF_two_gate_DNA_fold=ratio,
                                  MYC_fold_if_proxy_transferred=center*ratio,
                                  peptide_MYC_fold_if_proxy_transferred=assay["MYC_sequence_median_over_histones"]*ratio)
        require(set(records) == {"C1_A","C1_B","C1_C","C2_A","C2_B","C2_C","C2_D"}, "Incomplete 24 h IF blocks")
        output[label] = dict(histone_relative_MYC=center,DNA_fold_for_equal_MYC=1/center,blocks=records)
    return dict(comparisons=output, IF_wells={k:dict(v) for k,v in observations.items()},
                excel_sha256=sha(path), histone_sha256=sha(source))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("excel",type=Path)
    save(RESULTS / "myc_gross_dna_gate_sensitivity.json.gz",review(cli.parse_args().excel))
