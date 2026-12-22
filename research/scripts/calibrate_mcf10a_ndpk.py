"""Translate the human ATP/GDP assay to active-site equivalents in the finite cell."""
import argparse
import csv
import io
import tarfile
from pathlib import Path

from score_flat90_transfer import ROOT, RESULTS, require, save, sha
from vhcell import glycolysis_minute_reference_v1 as core

AVOGADRO = 6.02214076e23
TURNOVER_PER_SECOND = 120.
PLAN = ROOT/"docs/MCF10A_NDP_KINASE_PLAN.md"


def calibrated_parameters(sites, volume):
    require(isinstance(sites, int) and sites >= 0 and volume > 0, "Invalid active-site count or compartment")
    nominal = core.nominal_parameters()
    assay = core.nominal_initial_state()
    assay.update(ATP=.005, NDP=.001, ADP=0., NTP=0.)
    saturation = core.rates(assay, {**nominal, "NDPK_Vmax":1.})["NDPK"]
    require(0 < saturation < 1 and nominal["NDPK_Vmax"] == 0, "Unexpected nominal or HPLC chemistry")
    concentration = sites/(AVOGADRO*volume)
    capacity = TURNOVER_PER_SECOND*60*concentration/saturation
    return {**nominal, "NDPK_Vmax":capacity}, dict(sites_per_cell=sites, compartment_L=volume, active_M=concentration,
            assay_saturation=saturation, effective_vmax_M_per_min=capacity, turnover_per_second=TURNOVER_PER_SECOND)


def read_abundance(folder, gene_table):
    ruler = folder/"wellcomeopenres-3-15665-s0005.tgz"
    require(sha(ruler) == "46295b02efc65eef37a53064ea870d6cbb156fede90a3b20d87b5b9c1dfeac76" and
            sha(gene_table) == "f3797927b6f43e85aa9a1e00c503bd7377f514c13c6a1a1e874786e6ffe80ffb",
            "Unexpected basal or ligand proteome")
    with tarfile.open(ruler) as archive:
        entry, = archive.getmembers()
        with archive.extractfile(entry) as stream:
            proteins = [r for r in csv.DictReader(io.TextIOWrapper(stream)) if r["gene"] in ("NME1","NME2")]
    require({r["accession"] for r in proteins} == {"P15531","P22392-2"} and len(proteins) == 2, "Unexpected ruler group")
    with gene_table.open() as stream:
        ligand = [r for r in csv.DictReader(stream,delimiter="\t") if r["Index"] in ("NME1","NME2")]
    require({r["ProteinID"] for r in ligand} == {"P15531","P22392"} and len(ligand) == 2, "Unexpected parental group")
    contrasts = {r["Index"]:dict(accession=r["ProteinID"], spectra=int(r["NumberPSM"]), folds={
        t: float(r["egf_"+t])/float(r["pbs_"+t]) for t in ("1hr","24hr")}) for r in ligand}
    return dict(ruler=proteins, parent_egf=contrasts, assay_conditions=dict(ATP_mM=5, GDP_mM=1, temperature_C=20,
                reference="https://pubmed.ncbi.nlm.nih.gov/9488696/"), sensitivity={
                n:calibrated_parameters(n, 5.25e-12)[1] for n in (1000,10000)},
                source_sha256={p.name:sha(p) for p in (ruler,gene_table,PLAN,Path(__file__))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_directory", type=Path)
    cli.add_argument("gene_table",type=Path)
    args = cli.parse_args()
    save(RESULTS/"mcf10a_ndpk_capacity.json.gz", read_abundance(args.source_directory, args.gene_table))
