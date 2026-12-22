"""Verify the durable sources and extract the hard-gene and broad-panel results for the primary OSM/EGF cell."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path

from forecast_osm_timed_production import OUT
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

SBML="MCF10A-OSM-EGF-timed-fragments10.xml.gz"
BLOB="85cbb1daa6f8138c5d53947387dfefa6d73f36b0929f5d9eb739eb2009e3b8ee"
MODEL="daabc0a836e7beee9e0ebfacfcfe3e460eb3284f01ab37d197bb5c8308906eed"


def check_source(path,record):
    require(path.stat().st_size==record["bytes"] and sha(path)==record["sha256"],"Changed source "+path.name)
    logical=record.get("source_sha256",record.get("uncompressed_sha256"))
    if logical:
        digest=sha256()
        size=0
        with gzip.open(path,"rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):
                digest.update(block)
                size+=len(block)
        require(digest.hexdigest()==logical and size==record.get("uncompressed_bytes",size),"Changed expanded source "+path.name)


def run(directory):
    sources=RESULTS/"osm_egf_raw_source_manifest.json.gz"
    supplementary=RESULTS/"osm_protein_single_source_manifest.json.gz"
    extra=read_json(supplementary)
    physical=read_json(sources)["files"]|extra["files"]
    for name,r in physical.items():
        check_source(directory/name,r)
    check_source(directory/extra["derived"]["file"],extra["derived"])
    for p in (ROOT/"models"/SBML,directory/SBML):
        require(sha(p)==BLOB and sha256(gzip.decompress(p.read_bytes())).hexdigest()==MODEL,"Incorrect primary model")
    score=RESULTS/"osm_egf_count_native_transfer.json.gz"
    standard=RESULTS/"osm_egf_timed_native_fragments10_standard.json.gz"
    tight=RESULTS/"osm_egf_timed_native_fragments10_tight.json.gz"
    measures=read_json(score)
    for p in (standard,tight):
        require(read_json(p)["sbml_sha256"]==MODEL and measures["primary"]["source_sha256"][p.name]==sha(p),"Simulation readback mismatch")
    historical=read_json(OUT)["historical"]
    records={**measures["bulk"],**{c+"_OSM_vs_EGF":r["all"] for c,r in measures["single"].items()}}
    per_gene={}
    panels={}
    for name,study in records.items():
        per_gene[name]={}
        for g in historical:
            if g in study["genes"]:
                row=study["genes"][g]
                base=row["errors"]["constant"]
                error=row["errors"]["fragments10"]
                per_gene[name][g]=dict(observed_log2=row["observed"][0],predicted_log2=row["predicted"]["fragments10"][0],
                                        model_absolute_error=error,constant_absolute_error=base,gain=base-error)
        panels[name]={p:dict(n=r["n"],constant_mae=r["mae"]["constant"],model_mae=r["mae"]["fragments10"],
                              wins=r["wins"]["fragments10"],gains_above_005=r["gains_above_005"]["fragments10"]) for p,r in study["panels"].items()}
    return dict(model_file=SBML,gzip_sha256=BLOB,xml_sha256=MODEL,released_gene_roster=historical,hard_gene_readouts=per_gene,panels=panels,
        remote_data_directory="data/osm-stat3-transfer",physical_input_count=len(physical),physical_input_bytes=sum(r["bytes"] for r in physical.values()),
        original_scanners_verified=sum("source_sha256" in r for r in physical.values()),derived_author_tags=extra["derived"],
        sources={p.name:sha(p) for p in (sources,supplementary,score,standard,tight,OUT)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(RESULTS/"osm_egf_primary_release.json.gz",run(cli.parse_args().directory))
