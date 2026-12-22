"""Study 832. Public technical metadata and a single bounded header per series."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import build_opener, HTTPRedirectHandler, Request
import zlib


ROOT = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-polysome-candidate")
PLAN = "194a5eabd86104b406dba1a74e7239cd8ada1e0d67e8939ec61f8d4c2ea51f2c"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE201299&targ="
ENA = "https://www.ebi.ac.uk/ena/portal/api/filereport?accession="
FIELDS = ("study_accession,secondary_study_accession,experiment_accession,run_accession,"
          "sample_accession,center_name,scientific_name,sample_title,library_name,library_strategy")
ATLAS = "https://ftp.ebi.ac.uk/pub/databases/microarray/data/atlas/experiments/E-MTAB-6298/E-MTAB-6298"
PROJECTS = {"Tohoku":"PRJNA830837","Curitiba":"PRJEB23884"}
PMIDS = {"Tohoku":"35636512","Curitiba":"31989002"}
SOURCES = {"Tohoku":"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201299/suppl/GSE201299_Count_raw.txt.gz",
           "NCBI":"https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/GSE201nnn/GSE201299_raw_counts_GRCh38.p13_NCBI.tsv.gz",
           "Curitiba":ATLAS+"-raw-counts.tsv"}
SIZES = {"Tohoku":4541103,"Curitiba":6088367,"NCBI":430321}
MODIFIED = "Mon, 02 Jan 2023 00:09:52 GMT"
NCBI_HEAD = "de0a205447a94efd43edfdadaf1b5c10e9429e28dcfabf922bb41992332094ee"
NCBI_PLAN = "237dd17efe708fcf002889165638d7f6d5ad5f2428d0edb5ccf24c3466470825"
METADATA = {"series.txt":GEO+"self&form=text&view=brief","samples.txt":GEO+"gsm&form=text&view=brief",
            "atlas.tsv":ATLAS+".condensed-sdrf.tsv"}
for site,project in PROJECTS.items():
    METADATA[site+".tsv"] = ENA+project+"&result=read_run&fields="+FIELDS
    METADATA[site+".json"] = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query="
                              "EXT_ID:"+PMIDS[site]+"%20AND%20SRC:MED&format=json")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def save(path,record):
    with path.open("x") as stream:
        print(json.dumps(record,indent=2,ensure_ascii=False),file=stream)


def metadata():
    """Only sample dictionaries and bibliographic APIs, with no expression attachments."""
    folder = ROOT/"metadata"
    for name,url in METADATA.items():
        path = folder/name
        if not path.exists():
            time.sleep(.5)
            with build_opener().open(Request(url),timeout=45) as response:
                require(response.status==200 and response.url==url,"Changed metadata source")
                body = response.read(500000)
            require(0<len(body)<500000 and b"<html" not in body.lower(),"Unexpected metadata")
            with path.open("xb") as stream:
                stream.write(body)
            print("Saved metadata",name,flush=True)
    save(ROOT/"sources.json",{name:dict(url=url,sha256=sha256((folder/name).read_bytes()).hexdigest())
                              for name,url in METADATA.items()})

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise ValueError("Unexpected redirect")


def inspect(site,opener,pause=0.,signature=False):
    """Stop at LF. No decoder flush, no second line, no prefix persisted."""
    url,size = SOURCES[site],SIZES[site]
    decoder = None if site=="Curitiba" else zlib.decompressobj(31)
    line,ranges = bytearray(),[]
    for start in range(0,2048,128):
        end = start+127
        if start and pause:
            time.sleep(pause)
        request = Request(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
        with opener.open(request,timeout=45) as response:
            fields = response.headers
            content = f"bytes {start}-{end}/{size}"
            require(response.status==206 and response.url==url and not fields.get_all("Location")
                    and fields.get_all("Content-Range")==[content]
                    and fields.get_all("Content-Length")==["128"]
                    and fields.get_all("Content-Encoding",["identity"])==["identity"]
                    and len(fields.get_all("Last-Modified",[]))==1 and len(fields.get_all("ETag",[]))<=1,
                    "Unexpected partial response")
            identity = fields["Last-Modified"],fields.get("ETag")
            require(site!="NCBI" or identity[0]==MODIFIED,"Changed NCBI timestamp")
            if start:
                require(identity==first,"File changed during header retrieval")
            else:
                first = identity
            consumed = sha256()
            for n in range(1,129):
                unit = response.read(1)
                require(len(unit)==1,"Truncated response")
                consumed.update(unit)
                while True:
                    try:
                        byte = unit if decoder is None else decoder.decompress(unit,1)
                    except zlib.error:
                        raise ValueError("Bad compressed header") from None
                    if not byte:
                        break
                    require((signature or byte!=b"\x00") and len(line)<4096,"Non-text or oversized header")
                    line.extend(byte)
                    if signature and (len(line)==4 or byte==b"\n"):
                        magic = [(b"\xff\xfe","UTF-16LE"),(b"\xfe\xff","UTF-16BE"),
                                 (b"PK\x03\x04","ZIP"),(b"\xd0\xcf\x11\xe0","OLE"),
                                 (b"\x1f\x8b","GZIP")]
                        kind = next((name for token,name in magic if line.startswith(token)),"unknown")
                        ranges.append(dict(content_range=content,consumed=n,consumed_sha256=consumed.hexdigest()))
                        return dict(format=kind,decoded=len(line),url=url,modified=first[0],ranges=ranges)
                    if byte==b"\n" or decoder is None:
                        break
                    unit = decoder.unconsumed_tail
                if line.endswith(b"\n"):
                    break
            ranges.append(dict(content_range=content,consumed=n,consumed_sha256=consumed.hexdigest()))
        if line.endswith(b"\n"):
            break
    require(line.endswith(b"\n"),"No complete technical header")
    sep = "\t" if b"\t" in line else ","
    try:
        labels = next(csv.reader([line.decode("utf-8-sig")],delimiter=sep,strict=True))
    except (UnicodeError,csv.Error):
        raise ValueError("Header decoding failed") from None
    require(sum(bool(re.search("[A-Za-z]",v)) for v in labels)>=8,"Unrecognized header")
    return dict(url=url,size=size,modified=first[0],etag=first[1],ranges=ranges,header=labels,
                header_sha256=sha256(line).hexdigest(),delimiter=sep)


def assign(labels,annotations,slots,field):
    keys = [slot[field] for slot in slots]
    offset = len(annotations)
    require(labels[:offset]==annotations and len(keys)==len(set(keys))
            and len(labels)==len(set(labels))==len(keys)+offset
            and set(labels[offset:])==set(keys),"Unresolved header assignment")
    return [dict(row,column=labels.index(row[field])) for row in slots]

SOURCE_PIN = "f962832a9c0f318b4d9b2f6b528cea37cdf8f932f4997535703024d792806500"


def load():
    def checked(path,pin):
        body = path.read_bytes()
        require(sha256(body).hexdigest()==pin,"Changed source")
        return body.decode()
    checked(ROOT/"plan.md",PLAN)
    catalog = json.loads(checked(ROOT/"sources.json",SOURCE_PIN))
    require({k:v["url"] for k,v in catalog.items()}==METADATA,"Changed metadata inventory")
    return {name:checked(ROOT/"metadata"/name,row["sha256"]) for name,row in catalog.items()}


def tohoku(records,runs):
    series = records["series.txt"].splitlines()
    required = {"^SERIES = GSE201299","!Series_contact_institute = Tohoku university",
                "!Series_pubmed_id = "+PMIDS["Tohoku"],
                "!Series_relation = BioProject: https://www.ncbi.nlm.nih.gov/bioproject/"+PROJECTS["Tohoku"],
                "!Series_supplementary_file = "+SOURCES["Tohoku"].replace("https://","ftp://")}
    require(required.issubset(series) and "biologically duplicated" in records["series.txt"],"GEO design")
    ids = {x.split(" = ")[1] for x in series if x.startswith("!Series_sample_id = ")}
    specimens = records["samples.txt"].split("^SAMPLE = ")[1:]
    samples = {s.splitlines()[0]:s for s in specimens}
    require(len(ids)==len(specimens)==8 and ids==set(samples)=={r["library_name"] for r in runs},"GSM map")
    for run in runs:
        gsm = run["library_name"]
        sample = samples[gsm]
        match = re.fullmatch(r"(Input|Polysome)-(C|T)-([12])",run["title"])
        require(match and run["library_strategy"]=="RNA-Seq","Invalid Tohoku label")
        kind,arm,k = match.groups()
        fraction = "Total RNA" if kind=="Input" else "Polysome bound RNA"
        exposure = "No drug" if arm=="C" else "MAT2 inhibitor (Cycloleucine)"
        keys = {"!Sample_title = "+run["title"],"!Sample_organism_ch1 = Homo sapiens",
                "!Sample_characteristics_ch1 = cell line: HeLa cell line",
                "!Sample_characteristics_ch1 = sample rna type: "+fraction,
                "!Sample_characteristics_ch1 = treatment: "+exposure,
                "!Sample_relation = BioSample: https://www.ncbi.nlm.nih.gov/biosample/"+run["sample"],
                "!Sample_relation = SRA: https://www.ncbi.nlm.nih.gov/sra?term="+run["experiment"]}
        require(keys.issubset(sample.splitlines()) and "featureCounts" in sample,"GSM conflict")
        run.update(arm="control" if arm=="C" else "cycloleucine",rep=int(k),
                   fraction="input" if kind=="Input" else "poly",use="primary")


def curitiba(records,runs):
    atlas = {}
    for line in records["atlas.tsv"].splitlines():
        study,_,run,_,field,value,*_ = line.split("\t")
        row = atlas.setdefault(run,{})
        require(study=="E-MTAB-6298" and field not in row,"Duplicate or mixed atlas annotations")
        row[field] = value
    require(set(atlas)=={r["run"] for r in runs},"Atlas run inventory")
    protocols = {"CT":"none","ADI":"24 hours with hMSC Adipogenic Differentiation Bullet Kit",
                 "OST":"24 hours with hMSC Osteogenic Bullet Kit"}
    fractions = {"Total":"total","Poly":"polysome","Mono":"monosome","Free":"free"}
    donors = ["TL01","TL02","TL10"]
    for row in runs:
        donor,arm,kind = row["title"].split("_")
        note = atlas[row["run"]]
        require("FIOCRUZ - PARANA - Instituto Carlos Chagas" in row["center"]
                and row["library_strategy"]=="OTHER" and row["library_name"]==row["title"]+"_s"
                and note["organism"]=="Homo sapiens" and note["individual"]==donor and donor in donors
                and note["cell type"]=="adipose tissue derived mesenchymal stem cell"
                and note["disease"]=="normal" and note["protocol"]==protocols.get(arm)
                and note["fraction"]==fractions.get(kind),"Atlas or ENA specimen conflict")
        use = "primary" if arm in ("ADI","CT") else "sensitivity"
        row.update(arm={"CT":"control","ADI":"adipogenesis","OST":"osteogenesis"}[arm],
                   fraction={"Total":"input","Poly":"poly"}.get(kind,fractions[kind]),donor=donor,
                   rep=1+donors.index(donor),use=use if kind in ("Total","Poly") else "excluded")


def enroll(records):
    sites,ids,authors = {},set(),set()
    for site,project in PROJECTS.items():
        [article] = json.loads(records[site+".json"])["resultList"]["result"]
        names = {name.casefold() for name in article["authorString"].strip(".").split(", ")}
        require(article["id"]==PMIDS[site] and len(names)>1 and not names.intersection(authors),
                "Publication or authorship conflict")
        authors.update(names)
        runs = []
        for row in csv.DictReader(records[site+".tsv"].splitlines(),delimiter="\t"):
            keys = {k:row[k+"_accession"] for k in ("run","sample","experiment")}
            require(row["study_accession"]==project and row["scientific_name"]=="Homo sapiens"
                    and len(set(keys.values()))==3 and all(keys.values()) and not ids.intersection(keys.values()),
                    "Overlapping or invalid human specimens")
            ids.update(keys.values())
            runs.append(dict(**keys,title=row["sample_title"],library_name=row["library_name"],
                             library_strategy=row["library_strategy"],center=row["center_name"]))
        if site=="Tohoku":
            tohoku(records,runs)
            series,lab = "GSE201299","Tohoku University"
            arms,fracs,n = ["control","cycloleucine"],["input","poly"],2
        else:
            curitiba(records,runs)
            series,lab = "E-MTAB-6298","Fiocruz Paraná, Instituto Carlos Chagas"
            arms,fracs,n = ["control","adipogenesis","osteogenesis"],["input","poly","free","monosome"],3
        expected = set(product(arms,fracs,range(1,n+1)))
        require(len(expected)==len(runs) and {(r["arm"],r["fraction"],r["rep"]) for r in runs}==expected,
                "Incomplete assay inventory")
        sites[site] = dict(series=series,project=project,pmid=PMIDS[site],lab=lab,slots=runs)
    return sites


def approve(note):
    require(note["listing"]["contains_filename"] and not note["listing"]["challenge"],"NCBI listing")
    head,partial = note["checks"]
    for row in (head,partial):
        require(row["method"]=="HEAD" and row["url"]==SOURCES["NCBI"]
                and row["response"]["Accept-Ranges"]=="bytes"
                and row["response"]["Content-Type"]=="application/x-gzip"
                and row["response"]["Last-Modified"]==MODIFIED,"Unapproved source")
    require(head["status"]==200 and head["response"]["Content-Length"]==str(SIZES["NCBI"])
            and partial["status"]==206 and partial["response"]["Content-Length"]=="128"
            and partial["response"]["Content-Range"]=="bytes 0-127/430321","NCBI range preflight")


def bind(site,labels,rows):
    if site=="Curitiba":
        return assign(labels,["Gene ID","Gene Name"],rows,"run")
    require(site=="Tohoku" and labels[0] in ("GeneID","Gene ID"),"Invalid annotation")
    return assign(labels,[labels[0]],rows,"library_name")


def preflight():
    body = (ROOT/"alternate-direct.json").read_bytes()
    require(sha256(body).hexdigest()==NCBI_HEAD
            and sha256((ROOT/"ncbi-plan.md").read_bytes()).hexdigest()==NCBI_PLAN,"Changed authorization")
    approve(json.loads(body))
    return enroll(load())


def collect_ncbi():
    preflight()
    dest = ROOT/"NCBI.header.json"
    require(not dest.exists(),"Already inspected")
    save(dest,inspect("NCBI",build_opener(NoRedirect()),pause=.5))

HEADERS = {"Tohoku.signature.json":"dde286ef9ef9cd087bb9ad37a44f56e32dd92ec03448977504ddf76684891938",
           "Curitiba.header.json":"a16cb074b328b648819d6a58c4aaab440b5499a7732207db4a478dbcb087ad42",
           "NCBI.header.json":"8951a5b0cf4c7bfb7be17c292972aca4d3c541b6dd682601148a4bd49eb72dd4"}


def issue():
    """Reconstruct the technical receipt offline without opening the study count tables."""
    sites = preflight()
    evidence = {}
    for filename,pin in HEADERS.items():
        body = (ROOT/filename).read_bytes()
        require(sha256(body).hexdigest()==pin,"Changed technical evidence")
        evidence[filename] = json.loads(body)
    for site,record in sites.items():
        origin = "NCBI" if site=="Tohoku" else site
        assay = evidence[origin+".header.json"]
        require(assay["url"]==SOURCES[origin] and assay["size"]==SIZES[origin] and assay["delimiter"]=="\t",
                "Changed assay source")
        record["slots"] = sorted(bind(site,assay["header"],record["slots"]),key=lambda r:r["column"])
        record.update(assay)
    return dict(study=832,plan=PLAN,ncbi_plan=NCBI_PLAN,code=sha256(Path(__file__).read_bytes()).hexdigest(),
                metadata=SOURCE_PIN,headers=HEADERS,ncbi_head=NCBI_HEAD,eligible=True,outcomes_authorized=False,
                original_tohoku=dict(status="unresolved",**evidence["Tohoku.signature.json"]),
                minimum_genes=10000,minimum_chromosomes=20,sites=sites)


if __name__=="__main__":
    if sys.argv[1:]==["issue"]:
        path = ROOT/"issued.json"
        save(path,issue())
        print(sha256(path.read_bytes()).hexdigest())
    else:
        raise ValueError("Use issue for the offline technical check")
