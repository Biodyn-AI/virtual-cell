"""Study 808. Technical first rows only, with bounded ranges and a single-byte inflater."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import time
from urllib.request import build_opener, Request
import xml.etree.ElementTree as ET
import zlib

from scripts import systems_redistribution_design as previous
from scripts.systems_redistribution_design import checked, manifest, require


REPO = Path(__file__).resolve().parents[1]
ROOT = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-18-systems-redistribution-differentiation")
PLAN = "6ba06c967d5cf4d4aafe112db816a5e4b3de611193734a0c2377d0bca46a116f"
SCREEN = "b7be4aa2ede289b18817221613f35580715e14c876f4c460040c56139ee1d5fe"
ROSTER = "6b5664c98f38528c1a21bd0f7b0f39f2966085a43df023d725791507999863a5"
ALIASES = "de75b4067c2f51f32f76c85d0792c6af81244445b4b5c4c9aacacac1075e6f12"
LEGACY = "b8396d6d73ec0cc11db3bc1c0ec72b504e0305b72ca004bf0438f4a988d42f53"
PREFIX = 16384


def ledger(root):
    checked(root/"plan.md",PLAN)
    checked(REPO/"docs/repeat_systems_redistribution_differentiation_plan.md",PLAN)
    checked(Path(previous.__file__),LEGACY)
    base = root.with_name("2026-12-18-systems-redistribution-screen")
    files = manifest(base/"SHA256SUMS",SCREEN)
    aliases = manifest(root/"aliases.sha256",ALIASES)
    require(files["validation.json"]==ROSTER,"Unrecognized cohort")
    sites = json.loads(checked(base/"validation.json",ROSTER))["sites"]
    require(list(sites)==["Brown","Leuven"],"Unexpected panels")
    for site,entry in sites.items():
        name = "metadata/"+entry["project"]+".ncbi.json"
        sra = json.loads(checked(root/name,aliases[name]))["records"]
        lookup = {row["experiment"]:row["values"] for row in sra}
        code = entry["series"]
        def source(kind):
            key = "metadata/"+code+"."+kind+".json"
            return json.loads(checked(base/key,files[key]))
        samples = source("gsm")["metadata"]
        runs = {run["experiment_accession"]:run for run in source("runs")["records"]}
        require(len(samples)==len(runs)==len(sra) and set(lookup)==set(runs),"Run coverage changed")
        require(entry["head"]==source("head") and entry["head"]["url"]==
                f"https://ftp.ncbi.nlm.nih.gov/geo/series/{code[:-3]}nnn/{code}/suppl/"+entry["file"],
                "Unexpected supplement")
        ids = {}
        for record in samples:
            gsm = record["id"]
            [exp] = re.findall(r"SRX[0-9]+"," ".join(record["Sample_relation"]))
            values = lookup[exp]
            run = runs[exp]
            require(run["tax_id"]=="9606" and record["Sample_title"]==[run["sample_title"]]
                    and gsm+"_r1" in values and exp in values and run["run_accession"] in values,
                    "Unexpected SRA assignment")
            if site=="Leuven":
                [alias] = [s[:-4] for s in values if s.endswith(".bam")]
                hit = re.fullmatch(r"hiPSCs_(D[0-9]+X?)_(HP|TotRNA)_rep([ABC])",run["sample_title"])
                require(hit and alias==f"{hit[3]}_{hit[1]}_{hit[2]}","Unexpected filename stem")
                ids[gsm] = alias
            else:
                ids[gsm] = run["sample_title"]
        require(len(ids)==len(set(ids.values()))==len(samples),"Ambiguous names")
        entry["identities"] = ids
        for row in entry["selected"]:
            row["alias"] = ids[row["gsm"]]
    return sites


def transfer(response,meta,start,n):
    fields = response.headers
    extent = f"bytes {start}-{start+n-1}/{meta['size']}"
    require(response.url==meta["url"] and response.status==206 and "Location" not in fields
            and 0<=start and 0<n<=65536 and n<meta["size"] and start+n<=meta["size"]
            and fields.get_all("Content-Range")==[extent] and fields.get_all("Content-Length")==[str(n)]
            and fields.get_all("Last-Modified")==[meta["modified"]]
            and fields.get_all("Content-Encoding",["identity"])==["identity"],"Changed byte range")
    part = response.read(n)
    require(len(part)==n,"Incomplete prefix")
    return part


def brown(prefix):
    return dict(format="gzip",**previous.header(prefix))


def directory(get,size):
    """No tail scanning or generic archive extraction."""
    tag,disk,source,count,total,length,offset,comment = struct.unpack("<4s4H2IH",get(size-22,22))
    require(tag==b"PK\x05\x06" and disk==source==comment==0 and 1<=count==total<=200
            and 0<length<=65536 and offset+length==size-22,"Unsupported workbook directory")
    blob = get(offset,length)
    files,pos = {},0
    for _ in range(count):
        fields = struct.unpack_from("<4s6H3I5H2I",blob,pos)
        tag,_,_,flags,kind,_,_,_,packed,_,name,extra,comment,_,_,_,local = fields
        require(tag==b"PK\x01\x02" and not flags&1,"Unsupported workbook entry")
        label = blob[pos+46:pos+46+name].decode("utf-8")
        require(label not in files,"Duplicate archive member")
        files[label] = (local,packed,kind,flags)
        pos += 46+name+extra+comment
    require(pos==length,"Invalid central directory")
    return files,sha256(blob).hexdigest()


def prefix(get,files,key):
    require(key in files,"Missing XML member")
    offset,packed,kind,flags = files[key]
    require(kind==8 and packed>1,"Unsupported compression")
    header = struct.unpack("<4s5H3I2H",get(offset,30))
    require(header[0]==b"PK\x03\x04" and header[2:4]==(flags,kind),"Changed local record")
    name,extra = header[-2:]
    require(0<name+extra<=4096,"Oversize local metadata")
    require(get(offset+30,name+extra)[:name]==key.encode(),"Wrong XML member")
    # Leave at least one compressed byte unread even in a small archive.
    return get(offset+30+name+extra,min(PREFIX,packed-1))


def first(blob,element,count):
    """Stop the inflater exactly when the requested XML closing tag is parsed."""
    parser = ET.XMLPullParser(events=("end",))
    inflater = zlib.decompressobj(-15)
    records,raw = [],bytearray()
    for _ in range(65536):
        byte = inflater.decompress(blob,1)
        require(byte,"Truncated XML prefix")
        raw.extend(byte)
        require(not raw.endswith(b"<!DOCTYPE"),"Unexpected document type")
        blob = inflater.unconsumed_tail
        parser.feed(byte)
        if byte!=b">":
            continue
        # Expat may defer partial tokens. Drain XML events before asking zlib for another byte.
        parser.flush()
        for _,node in parser.read_events():
            if node.tag.rsplit("}",1)[-1]==element:
                records.append(node)
                if len(records)==count:
                    return records,sha256(raw).hexdigest()
    raise ValueError("Header output too long")


def text(node):
    return "".join(t.text or "" for t in node.iter() if t.tag.rsplit("}",1)[-1]=="t")


def excel(get,size):
    files,pin = directory(get,size)
    sheets = [k for k in files if re.fullmatch(r"xl/worksheets/[^/]+\.xml",k)]
    require(sheets==["xl/worksheets/sheet1.xml"],"Ambiguous worksheet")
    [row],digest = first(prefix(get,files,sheets[0]),"row",1)
    require(row.get("r")=="1","Expected first row")
    labels,ids = {},{}
    for cell in row:
        ref = re.fullmatch(r"([A-Z]+)1",cell.get("r",""))
        require(ref and cell.tag.rsplit("}",1)[-1]=="c","Unexpected header cell")
        position = 0
        for char in ref[1]:
            position = 26*position+ord(char)-64
        require(0<position<=256 and position not in labels,"Unexpected column index")
        labels[position] = ""
        if not len(cell):
            continue
        if cell.get("t")=="s":
            require(len(cell)==1 and cell[0].tag.rsplit("}",1)[-1]=="v","Invalid string index")
            ids[position] = int(cell[0].text)
        else:
            require(cell.get("t")=="inlineStr","Expected text labels")
            labels[position] = text(cell)
    strings_pin = None
    if ids:
        count = len(set(ids.values()))
        require(set(ids.values())==set(range(count)),"Shared strings not contiguous from zero")
        strings,strings_pin = first(prefix(get,files,"xl/sharedStrings.xml"),"si",count)
        for position,index in ids.items():
            labels[position] = text(strings[index])
    require(len(labels)>=12 and sum(bool(s) for s in labels.values())>=12,"Insufficient labels")
    names = [labels.get(k,"") for k in range(1,max(labels)+1)]
    return dict(format="xlsx",header=names,header_sha256=digest,strings_sha256=strings_pin,
                shared_ids=sorted(ids.values()),directory_sha256=pin,sheet=sheets[0])


def collect(site):
    meta = ledger(ROOT)[site]["head"]
    dest = ROOT/"metadata"/(site+".header.json")
    require(not dest.exists(),"Already inspected")
    ranges = []
    opener = build_opener(previous.NoRedirect())
    def get(start,n):
        require(0<=start and 0<n<=65536 and n<meta["size"] and start+n<=meta["size"],"Invalid range")
        time.sleep(.65)
        request = Request(meta["url"],headers={"Range":f"bytes={start}-{start+n-1}","Accept-Encoding":"identity"})
        with opener.open(request,timeout=45) as response:
            part = transfer(response,meta,start,n)
        ranges.append(dict(offset=start,length=n,sha256=sha256(part).hexdigest()))
        return part
    try:
        labels = brown(get(0,PREFIX)) if site=="Brown" else excel(get,meta["size"])
        record = dict(status="inspected",**labels)
    except (ValueError,ET.ParseError,zlib.error,struct.error,OSError) as exc:
        # Keep failure evidence without exposing unrecognized text.
        record = dict(status="unresolved",error=type(exc).__name__)
        if type(exc)==ValueError and str(exc).startswith(("Ambiguous worksheet","Missing XML member",
                "Shared strings not contiguous","Unsupported","Changed byte range","Expected text labels",
                "Truncated XML prefix","Unrecognized header","Header output too long")):
            record["reason"] = str(exc)
    with dest.open("x") as stream:
        print(json.dumps(dict(ranges=ranges,**record),indent=2),file=stream)


HEADERS = "66a6dccd419562af2befe6e9ad8872ead12e2f7db8e162b1b47b01737c082f70"


def brown_columns(rows,header):
    """Match the full state, fraction and replicate label. Do not rely on GEO sample order."""
    states = {"control":("Stem",""),"treated":("Differentiated","Diff")}
    fractions = {"poly":("Polysome-associated","polysomes"),"input":("Total","totalRna")}
    labels = {}
    for sample in rows:
        arm,fraction,rep = (sample[key] for key in ("arm","fraction","rep"))
        require(arm in states and fraction in fractions and rep in (1,2,3),"Unknown condition")
        state,suffix = states[arm]
        kind,code = fractions[fraction]
        require(sample["title"]==sample["alias"]==f"{state} {kind} RNA - Sample {rep}",
                "Ineligible sample title")
        labels[sample["gsm"]] = f"gbm{rep}{suffix}_{code}"
    require(len(rows)==len(labels)==12 and header[-1:]==["description"],"Incomplete contrast")
    return previous.columns(header[:-1],["#geneid"],labels)


def issue(root):
    """Offline assembly of one authenticated header and one unresolved technical record."""
    headers = manifest(root/"headers.sha256",HEADERS)
    sites = {}
    for site,entry in ledger(root).items():
        name = "metadata/"+site+".header.json"
        note = json.loads(checked(root/name,headers[name]))
        filename = entry["file"]
        meta = {key:entry["head"][key] for key in ("url","size","modified","etag")}
        info = {key:entry[key] for key in ("series","lab","project","platform","pmid","doi")}
        samples = [dict(row,file=filename) for row in entry["selected"]]
        info.update(samples=samples,units="counts",files={filename:dict(**meta,**note)})
        if site=="Brown":
            line = ("\t".join(note["header"])+"\r\n").encode()
            require(note["status"]=="inspected" and note["delimiter"]=="\t"
                    and sha256(line).hexdigest()==note["header_sha256"],"Changed technical header")
            columns = brown_columns(samples,note["header"])
            for sample in samples:
                column = columns[sample["gsm"]]
                sample.update(column=column,label=note["header"][column])
            info.update(status="ready",all_columns=columns)
        else:
            require(note["status"]=="unresolved" and "header" not in note,"Unexpected workbook access")
            info.update(status="unresolved",reason=note["reason"])
        sites[site] = info
    code = ("scripts/systems_redistribution_differentiation.py",
            "tests/test_systems_redistribution_differentiation.py","scripts/systems_redistribution_design.py")
    return dict(study=808,column_base=0,plan=PLAN,screen=SCREEN,roster=ROSTER,aliases=ALIASES,
                headers=HEADERS,code={p:sha256((REPO/p).read_bytes()).hexdigest() for p in code},
                sites=sites)


if __name__=="__main__":
    print(json.dumps(issue(ROOT),indent=2,sort_keys=True,allow_nan=False))
