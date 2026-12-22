"""Estimate oxygen-dependent RNA production and the genotype-specific component from human donor cells."""
import argparse
import csv
import gzip
import io
from pathlib import Path
import re
import tarfile

import numpy as np

from forecast_osm_stat3_rna import FORECAST
from forecast_osm_timed_production import fit_day
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from score_tgfb_cross_lab import geo_design

OUT=RESULTS/"hif_oxygen_rna_forecast.json.gz"
NAMES={"GSE122059_RAW.tar":"655cfa6847e0780bc034609b9f4d2141860ce47dddde742f172ed8ca818df1b9",
       "GSE122059_series_matrix.txt.gz":"66bfc29b54260fc41b4bd3ebdfbcbfd979456438b2851de67916e28cce0668df"}


def sequential(half,observed):
    early=1.-2.**(-180./half)
    second=1.-2.**(-1260./half)
    gain1=fit_day(0,early,observed[0])
    carry=gain1*early*(1-second)
    gain2=fit_day(carry,second,observed[1])
    return [gain1,gain2],np.log2([1.+early*gain1,1.+carry+second*gain2]).tolist()


def run(directory):
    require(all(sha(directory/n)==v for n,v in NAMES.items()),"Changed donor RNA archive or sample assignments")
    osm=read_json(FORECAST)
    genes={r["id"]:g for g,r in osm["genes"].items()}
    design=geo_design(directory/"GSE122059_series_matrix.txt.gz")
    labels=dict(zip(design["!Sample_geo_accession"][0],design["!Sample_title"][0],strict=True))
    samples={}
    with tarfile.open(directory/"GSE122059_RAW.tar") as archive:
        for member in archive.getmembers():
            gsm=member.name.split("_")[0]
            block,hours,batch=re.fullmatch(r"(wt|HIF1α-mutant) (normoxia|3h hypoxia|24h hypoxia) rep ([123])",labels[gsm]).groups()
            s=(block,{"normoxia":0,"3h hypoxia":3,"24h hypoxia":24}[hours],int(batch))
            require(s not in samples,"Repeated oxygen donor replicate")
            with gzip.GzipFile(fileobj=archive.extractfile(member)) as raw:
                reader=csv.reader(io.TextIOWrapper(raw),delimiter="\t")
                require(next(reader)==["x"],"Wrong normalized donor count header")
                measures={}
                for identifier,count in reader:
                    if identifier in genes:
                        g=genes[identifier]
                        require(g not in measures,"Duplicate oxygen gene assignment")
                        measures[g]=float(count)
            samples[s]=measures
    require(len(samples)==18,"Missing independent oxygen donor cultures")
    forecast={}
    for g,settings in osm["genes"].items():
        present=all(g in sample for sample in samples.values())
        measured={}
        if present:
            for genotype in ("wt","HIF1α-mutant"):
                measured[genotype]=np.array([[samples[genotype,h,i][g] for i in (1,2,3)] for h in (0,3,24)])
        eligible=present and all((v[0]>=10).all() for v in measured.values())
        fields={}
        for genotype in ("wt","HIF1α-mutant"):
            if present:
                x=measured[genotype]
                obs=np.log2((x[1:]+.5)/(x[0]+.5))
            else:
                obs=None
            gain,pred=sequential(settings["half_minutes"],obs) if eligible else ([0.,0.],[0.,0.])
            fields[genotype]=dict(gains=gain,log2=pred,observed=None if obs is None else obs.tolist(),
                                  normalized=None if not present else measured[genotype].tolist())
        forecast[g]=dict(id=settings["id"],eligible=bool(eligible),half_minutes=settings["half_minutes"],**fields)
    return dict(genes=forecast,historical=osm["historical"],minutes=[180,1440],source_sha256=NAMES,roster_sha256=sha(FORECAST),
                plan_sha256=sha(ROOT/"docs/HIF_OXYGEN_RNA_TRANSFER_PLAN.md"),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(OUT,run(cli.parse_args().directory))
