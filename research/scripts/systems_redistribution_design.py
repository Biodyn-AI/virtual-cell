"""Study 790. Validate human specimens and inspect bounded technical headers only."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import time
from urllib.request import build_opener, HTTPRedirectHandler, Request
import zlib


REPO = Path(__file__).resolve().parents[1]
ROOT = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-18-systems-redistribution-design")
PLAN = "5be0f0818942acc12f647ed199232e63292994dfe9d0e2cc77b15a5d558a618b"
PRIOR = "fe3f9eeb9288864db2777a5d7c2a9c52225a73c6388100cb0617dcd9c6b389ff"
ROSTER = "17a834bd7c128d97b8e09f0e1cd2f82fd036063b6df9d7c3cf4f1dd897f3f2ea"
LINEAGE = "55866cdab10053421ca4a3898327e4792348814dd29bd600442a1c4438fb04a9"
LIMIT = 16384
SITES = {"Colorado":("GSE202227","PRJNA835090","36259537",42),
         "Karolinska":("GSE239412","PRJNA999245","37880800",24)}


def require(valid,message):
    if not valid:
        raise ValueError(message)


def checked(path,pin):
    blob = path.read_bytes()
    require(sha256(blob).hexdigest()==pin,"Changed source record")
    return blob


def manifest(path,pin):
    return {name:digest for digest,name in
            (line.split("  ",1) for line in checked(path,pin).decode().splitlines())}


def match_runs(runs,rows,project):
    """Match all GEO specimens to human runs, including excluded treatment groups."""
    by_id = {run["library_name"]:run for run in runs}
    require(len(by_id)==len(runs)==len(rows)
            and set(by_id)=={row["id"] for row in rows},"Inconsistent sample records")
    for key in ("run_accession","experiment_accession","sample_accession"):
        require(len({run[key] for run in runs})==len(rows),"Duplicate run, experiment or sample")
    for row in rows:
        run = by_id[row["id"]]
        links = " ".join(row["Sample_relation"])
        require(row["Sample_organism_ch1"]==["Homo sapiens"] and run["tax_id"]=="9606"
                and run["scientific_name"]=="Homo sapiens" and run["study_accession"]==project
                and row["Sample_title"]==[run["sample_title"]]
                and re.fullmatch("SRR[0-9]+",run["run_accession"])
                and re.findall("SRX[0-9]+",links)==[run["experiment_accession"]]
                and re.findall("SAMN[0-9]+",links)==[run["sample_accession"]],
                "Specimen or human provenance mismatch")
    return by_id


def check_slot(site,entry,sample,run):
    arm,fraction,rep = entry["group"]
    drug,poly = arm=="treated",fraction=="poly"
    if site=="Colorado":
        condition = "everolimus" if drug else "Vehicle"
        kind = "heavy polysomes" if poly else "input"
        title = f"{kind} MOLM-13 cells, {condition} + hBMSC-CM, replicate {rep}"
        expected = {"cell line: MOLM-13","medium: hBMSC-CM",
                    "treatment: 10nM Everolimus" if drug else "treatment: Vehicle (DMSO)",
                    "rna fraction: enriched in heavy polysomes" if poly else "rna fraction: input RNAs"}
        duration = "12 hours"
    else:
        condition = "Rapamycin" if drug else "DMSO"
        title = f"WT_{condition}_rep{rep}_"+("Poly" if poly else "Total")
        expected = {"genotype: TSC1-Corrected WT","cell type: iPSC derived NPC","treatment: "+condition,
                    "library type: polysome associated mRNA" if poly else "library type: total mRNA"}
        duration = "2h with 50 nM rapamycin"
    require(title==entry["title"]==run["sample_title"]
            and expected.issubset(sample["Sample_characteristics_ch1"])
            and duration in " ".join(sample["Sample_treatment_protocol_ch1"])
            and "Assembly: hg38" in sample["Sample_data_processing"]
            and entry["biosample"]==run["sample_accession"]
            and entry["experiment"]==run["experiment_accession"],"Inconsistent selected arm")


def provenance(root):
    checked(root/"plan.md",PLAN)
    checked(REPO/"docs/repeat_systems_redistribution_design_plan.md",PLAN)
    old = root.with_name("2026-12-18-systems-redistribution-search")
    prior = manifest(old/"SHA256SUMS",PRIOR)
    roster = json.loads(checked(old/"validation.json",ROSTER))["provisional_roster"]
    files = manifest(root/"lineage.sha256",LINEAGE)

    def metadata(name):
        return json.loads(checked(root/"metadata"/name,files["metadata/"+name]))

    parent = metadata("GSE202230.series.json")["fields"]
    require("SuperSeries of: GSE202227" in parent["!Series_relation"]
            and parent["!Series_pubmed_id"]==["36259537"],"Unresolved parent series")
    enrolled, used, authors = {}, set(), set()
    for site,(code,project,pmid,n) in SITES.items():
        candidate = roster[code]
        series = metadata(code+".series.json")["fields"]
        data = []
        for kind in ("self","gsm"):
            name = code+"."+kind+".json"
            data.append(json.loads(checked(old/name,prior[name]))["metadata"])
        [record], samples = data
        links = series["!Series_relation"]
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{code[:-3]}nnn/{code}/suppl/{candidate['supplement']}"
        require(record["id"]==code and series["^SERIES"]==[code]
                and record["Series_pubmed_id"]==series["!Series_pubmed_id"]==[pmid]
                and series["!Series_contact_institute"]==[candidate["lab"]]
                and series["!Series_platform_id"]==[candidate["platform"]]
                and series["!Series_supplementary_file"]==[url.replace("https://","ftp://")]
                and (site!="Colorado" or "SubSeries of: GSE202230" in links)
                and any(link.endswith("/"+project) for link in links)
                and len(samples)==n and set(series["!Series_sample_id"])=={s["id"] for s in samples}
                and not authors.intersection(record["Series_contributor"]),"Study relationship changed")
        authors.update(record["Series_contributor"])
        runs = match_runs(metadata(project+".ena.json")["records"],samples,project)
        selected = candidate["rows"]
        require(len(selected)==12 and {tuple(r["group"]) for r in selected}==
                set(product(("control","treated"),("input","poly"),(1,2,3))),"Incomplete contrast")
        by_id = {row["id"]:row for row in samples}
        for entry in selected:
            gsm = entry["id"]
            run = runs[gsm]
            keys = {gsm,entry["biosample"],entry["experiment"],run["run_accession"]}
            require(not used.intersection(keys) and
                    by_id[gsm]["Sample_platform_id"]==[candidate["platform"]],"Reused specimen or platform")
            used.update(keys)
            check_slot(site,entry,by_id[gsm],run)
        enrolled[site] = dict(series=code,project=project,pmid=pmid,lab=candidate["lab"],
                              platform=candidate["platform"],runs=runs,selected=selected,url=url)
    return enrolled


def header(prefix):
    """Produce at most one byte per inflate call. Never flush or advance past the LF."""
    require(prefix.startswith(b"\x1f\x8b"),"Expected gzip")
    inflater = zlib.decompressobj(31)
    line = bytearray()
    for _ in range(4096):
        try:
            byte = inflater.decompress(prefix,1)
        except zlib.error:
            raise ValueError("Invalid gzip") from None
        require(byte and byte!=b"\x00","Missing or binary header")
        line.extend(byte)
        if byte==b"\n":
            break
        prefix = inflater.unconsumed_tail
    else:
        raise ValueError("Long header")
    delimiter = "\t" if b"\t" in line else ","
    try:
        labels = next(csv.reader([line.decode("utf-8-sig")],delimiter=delimiter,strict=True))
    except (UnicodeError,csv.Error):
        raise ValueError("Invalid technical header") from None
    require(sum(bool(re.search("[A-Za-z]",v)) for v in labels)>=12,"Unrecognized header")
    return dict(header=labels,header_sha256=sha256(line).hexdigest(),delimiter=delimiter)


def inspect_prefix(response,url):
    fields = response.headers
    ranges = fields.get_all("Content-Range",[])
    match = re.fullmatch(r"bytes 0-16383/([0-9]+)",ranges[0]) if len(ranges)==1 else None
    require(response.status==206 and response.url==url and match and int(match[1])>LIMIT
            and "Location" not in fields and fields.get_all("Content-Length")==[str(LIMIT)]
            and fields.get_all("Content-Encoding",["identity"])==["identity"]
            and len(fields.get_all("Last-Modified",[]))==1,"Unexpected partial response")
    prefix = response.read(LIMIT)
    require(len(prefix)==LIMIT,"Truncated prefix")
    return dict(url=url,size=int(match[1]),modified=fields["Last-Modified"],
                content_range=ranges[0],etag=fields.get("ETag"),**header(prefix))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise ValueError("Unexpected redirect")


def collect():
    opener = build_opener(NoRedirect())
    for site,entry in provenance(ROOT).items():
        url = entry["url"]
        dest = ROOT/"metadata"/(site+".header.json")
        require(not dest.exists(),"Already inspected")
        time.sleep(.65)
        request = Request(url,headers={"Range":f"bytes=0-{LIMIT-1}","Accept-Encoding":"identity"})
        with opener.open(request,timeout=45) as response:
            note = inspect_prefix(response,url)
        with dest.open("x") as stream:
            print(json.dumps(note,indent=2),file=stream)


HEADERS = "4e7132ee063780a9b8f5f09ac2c3dabf28126d16423dbfca3cbf248afa98b630"
SRA = "f3ae3427b4829d5c9b010919d9cd0068671c03a2804d4250320eb7c71320bdc4"


def original_names(runs,records):
    """Use paired original filename stems in SRA XML, never the GEO listing order."""
    lookup = {row["experiment"]:row["values"] for row in records}
    require(len(lookup)==len(records)==len(runs),"Repeated or incomplete SRA experiment")
    names = {}
    for gsm,run in runs.items():
        accession = run["experiment_accession"]
        aliases = lookup.get(accession,[])
        require(accession in aliases and run["run_accession"] in aliases and gsm+"_r1" in aliases,
                "SRA alias mismatch")
        pairs = [re.fullmatch(r"(.+)_S([0-9]+)_L([0-9]{3})_R([12])_001\.fastq\.gz",v)
                 for v in aliases if v.endswith(".fastq.gz")]
        require(len(pairs)==2 and all(pairs) and {m[4] for m in pairs}=={"1","2"}
                and len({m.groups()[:3] for m in pairs})==1,"Broken read pair assignment")
        names[gsm] = pairs[0][1]
    return names


def columns(header,annotations,names):
    count = len(annotations)
    require(header[:count]==annotations and len(header)==count+len(names)
            and len(set(header))==len(header) and set(header[count:])==set(names.values()),
            "Incomplete header correspondence")
    return {gsm:header.index(name) for gsm,name in names.items()}


def issue(root):
    """Offline assembly. Technical assignments for all columns include the excluded controls."""
    source = provenance(root)
    headers = manifest(root/"headers.sha256",HEADERS)
    sra = json.loads(checked(root/"metadata/PRJNA835090.ncbi.json",SRA))
    sites = {}
    for site,entry in source.items():
        path = "metadata/"+site+".header.json"
        note = json.loads(checked(root/path,headers[path]))
        line = ("\t".join(note["header"])+"\n").encode()
        require(note["url"]==entry["url"] and note["delimiter"]=="\t"
                and note["header_sha256"]==sha256(line).hexdigest()
                and note["content_range"]=="bytes 0-16383/"+str(note["size"]),"Changed header")
        runs = entry["runs"]
        if site=="Colorado":
            labels = original_names(runs,sra["records"])
            annotations = ["ID","Gene"]
        else:
            labels = {gsm:run["sample_title"] for gsm,run in runs.items()}
            annotations = ["geneID"]
        assignment = columns(note["header"],annotations,labels)
        filename = note["url"].split("/")[-1]
        selected = []
        for sample in entry["selected"]:
            gsm = sample["id"]
            arm,fraction,rep = sample["group"]
            selected.append(dict(gsm=gsm,biosample=sample["biosample"],experiment=sample["experiment"],
                                 run=runs[gsm]["run_accession"],title=sample["title"],arm=arm,
                                 fraction=fraction,rep=rep,file=filename,column=assignment[gsm],
                                 label=labels[gsm]))
        sites[site] = dict(status="ready",units="counts",samples=selected,all_columns=assignment,
                           files={filename:note},**{k:entry[k] for k in ("series","lab","project","platform","pmid")})
    methods = ("scripts/systems_redistribution_design.py","tests/test_systems_redistribution_design.py")
    return dict(study=790,column_base=0,plan=PLAN,prior=PRIOR,roster=ROSTER,lineage=LINEAGE,
                headers=HEADERS,sra=SRA,code={p:sha256((REPO/p).read_bytes()).hexdigest() for p in methods},
                sites=sites)


if __name__=="__main__":
    print(json.dumps(issue(ROOT),indent=2,sort_keys=True,allow_nan=False))
