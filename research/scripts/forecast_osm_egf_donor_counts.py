"""Recover low-basal ligand production where the physical RNA fragment counts support it."""
import argparse
import csv
import gzip
from pathlib import Path
import re

import numpy as np

from forecast_osm_egf_convergence import COMBINED
from forecast_osm_stat3_rna import FORECAST,MINUTES
from forecast_osm_timed_production import OUT,fit_day,split_kernel
from score_flat90_transfer import REG,ROOT,RESULTS,read_json,require,save,sha
from score_osm_timed_production import SEAL
from score_tgfb_cross_lab import geo_design

COUNTS=RESULTS/"osm_egf_donor_low_counts.json.gz"


def supported(counts,ligand,day,floor):
    return min([*counts["PBS"][day],*counts[ligand][day]])>=floor


def run(directory):
    require(sha(OUT)==SEAL,"Changed supported promoter coefficients")
    osm,egf=read_json(FORECAST),read_json(COMBINED)
    weak={g:r for g,r in osm["genes"].items() if not r["eligible"]}
    reg=read_json(REG)
    roster={r["id"]:(g,set(reg["genes"][g]["transcripts"])) for g,r in weak.items()}
    design=geo_design(directory/"gross-metadata.gz")
    titles=dict(zip(design["!Sample_geo_accession"][0],design["!Sample_title"][0],strict=True))
    expected={k:r[-1] for k,r in osm["donor_files"].items()}|egf["donor_sources"]
    require(len(expected)==18 and len(weak)==6,"Unexpected ligand donor roster")
    clocks={g:{a:np.zeros((2,3,2)) for a in ("PBS","EGF","OSM")} for g in weak}
    for name,digest in expected.items():
        path=directory/name
        require(sha(path)==digest,"Changed reference molecule estimates")
        ligand,clock,rep=re.fullmatch(r"(PBS|EGF|OSM)_(24|48)_C1_([ABC])_RNAseq",titles[name.split("_")[0]]).groups()
        entries={g:{} for g in weak}
        with gzip.open(path,"rt") as stream:
            for r in csv.DictReader(stream,delimiter="\t"):
                fields=r["target_id"].split("|")
                hit=roster.get(fields[1].split(".")[0])
                if hit and fields[0] in hit[1]:
                    gene=hit[0]
                    require(fields[5]==gene and fields[0] not in entries[gene],"Unresolved transcript assignment")
                    entries[gene][fields[0]]=[float(r["est_counts"]),float(r["tpm"])]
        for g,tx in roster.values():
            require(set(entries[g])==tx,"Missing expected donor isoform")
            clocks[g][ligand][int(clock)//24-1,"ABC".index(rep)]=np.sum(list(entries[g].values()),axis=0)
    report={}
    for g,arms in clocks.items():
        counts={a:v[:,:,0].tolist() for a,v in arms.items()}
        tpm={a:v[:,:,1].tolist() for a,v in arms.items()}
        require(np.allclose(tpm["PBS"],weak[g]["basal_TPM"]),"Wrong basal transcript amounts")
        profiles={}
        for label,coverage,threshold in (("fragments10",counts,10),("fragments20",counts,20),("TPM1",tpm,1)):
            gains={}
            for ligand,driver,prior in (("OSM",osm["driver"],weak[g]["observed_log2"]),("EGF",egf["measured_erk_driver"],egf["genes"][g]["observed_EGF"])):
                obs=np.log2((np.asarray(tpm[ligand])+.1)/(np.asarray(tpm["PBS"])+.1))
                require(np.allclose(obs,prior),"Reconstructed donor abundance ratios differ")
                use=[supported(coverage,ligand,day,threshold) for day in range(2)]
                first,second=split_kernel(weak[g]["half_minutes"],MINUTES,driver,[1440,2880],1440)
                values=None
                if use[0]:
                    a=fit_day(0,first[0],obs[0])
                    b=fit_day(a*first[1],second[1],obs[1]) if use[1] else a
                    values=[a,b]
                gains[ligand]=dict(days=use,gains=values)
            profiles[label]=gains
        pair=[min(counts[a][0])>=10 for a in ("OSM","EGF")]
        direct=np.log2((np.asarray(tpm["OSM"][0])+.1)/(np.asarray(tpm["EGF"][0])+.1))
        report[g]=dict(counts=counts,TPM=tpm,programs=profiles,paired_ligands=all(pair),direct_OSM_EGF=direct.tolist())
    return dict(genes=report,source_sha256=expected,registered_forecast_sha256=SEAL,
                plan_sha256=sha(ROOT/"docs/OSM_EGF_DONOR_COUNT_PLAN.md"),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(COUNTS,run(cli.parse_args().directory))
