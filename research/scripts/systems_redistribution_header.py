"""Study 810. Resolve first-row references only. The command-line entry point is offline."""
from hashlib import sha256
import json
import re
import time
from urllib.request import build_opener, Request
from xml.parsers.expat import ParserCreate
import zlib

from scripts import systems_redistribution_differentiation as prior
from scripts.systems_redistribution_design import checked, manifest, NoRedirect, require


ROOT = prior.ROOT.with_name("2026-12-18-systems-redistribution-header")
REPO = prior.REPO
PLAN = "b81e2eaf834f9d6222d1a29702e9e471c5cd41c68ab91bb922932ae787afa926"
ARCHIVE = "925c1a9677bb9d39d2b9e4f758063d61ed510762d4c9b29defe1f1c6d22159f9"
DESIGN = "b658170e018f47dde86294460678b7f29092c52fa065ca4ec13928053e1a67a5"
SHEET = "xl/worksheets/sheet1.xml"
STRINGS = "xl/sharedStrings.xml"
NAME = "GSE173106_HitCounts.xlsx"


def study808():
    checked(ROOT/"plan.md",PLAN)
    checked(REPO/"docs/repeat_systems_redistribution_header_plan.md",PLAN)
    files = manifest(prior.ROOT/"SHA256SUMS",ARCHIVE)
    require(files["issued/issued.json"]==DESIGN,"Unknown receipt")
    packet = json.loads(checked(prior.ROOT/"issued/issued.json",DESIGN))
    checked(REPO/"results/systems_redistribution_differentiation_issued.json",DESIGN)
    for name,pin in packet["code"].items():
        checked(REPO/name,pin)
    require(prior.issue(prior.ROOT)==packet,"Changed source records")
    return packet,packet["sites"]["Leuven"]["files"][NAME]


def replay(ranges,request):
    """Check extents before the request, then the payload before use."""
    pending = iter(ranges)
    def get(offset,n):
        entry = next(pending,None)
        require(entry and (offset,n)==(entry["offset"],entry["length"]),"Unapproved extent")
        block = request(offset,n)
        require(sha256(block).hexdigest()==entry["sha256"],"Changed byte range")
        return block
    return get


def indices(get,size):
    files,pin = prior.directory(get,size)
    sheets = [k for k in files if re.fullmatch(r"xl/worksheets/[^/]+\.xml",k)]
    require(sheets==[SHEET] and STRINGS in files,"Ambiguous worksheet")
    [row],digest = prior.first(prior.prefix(get,files,SHEET),"row",1)
    require(row.get("r")=="1","Expected first row")
    cells = {}
    for cell in row:
        ref = re.fullmatch(r"([A-Z]{1,2})1",cell.get("r",""))
        require(ref and cell.tag.rsplit("}",1)[-1]=="c" and ref[1] not in cells,
                "Invalid or repeated first-row address")
        value = None
        if len(cell):
            require(cell.get("t")=="s" and len(cell)==1 and cell[0].tag.rsplit("}",1)[-1]=="v"
                    and re.fullmatch(r"[0-9]{1,9}",cell[0].text or ""),"Non-reference cell")
            value = int(cell[0].text)
        cells[ref[1]] = value
    refs = {i for i in cells.values() if i is not None}
    require(30<=len(refs)<=len(cells)<=128,"Insufficient independent labels")
    start,end = min(refs),max(refs)
    return dict(cells=cells,first=start,last=end,internal_gaps=end+1-start-len(refs),
                directory_sha256=pin,header_sha256=digest,strings_member=files[STRINGS])


def remote(meta,ranges):
    opener = build_opener(NoRedirect())
    def request(start,n):
        require(0<=start and 0<n<=65536 and n<meta["size"] and start+n<=meta["size"],"Invalid range")
        time.sleep(.65)
        req = Request(meta["url"],headers={"Range":f"bytes={start}-{start+n-1}","Accept-Encoding":"identity"})
        with opener.open(req,timeout=45) as response:
            block = prior.transfer(response,meta,start,n)
        ranges.append(dict(offset=start,length=n,sha256=sha256(block).hexdigest()))
        return block
    return request


def stage_a():
    _,meta = study808()
    path = ROOT/"metadata/indices.json"
    require(not path.exists(),"Already inspected")
    ranges = []
    try:
        accept = replay(meta["ranges"],remote(meta,ranges))
        record = indices(accept,meta["size"])
        require(ranges==meta["ranges"],"Unexpected requests")
        note = dict(status="inspected",**record)
    except Exception as exc:
        # Never log unknown payloads or details carried in parser exceptions.
        note = dict(status="unresolved",error=type(exc).__name__)
    with path.open("x") as stream:
        print(json.dumps(dict(ranges=ranges,**note),indent=2),file=stream)


BPLAN = "26373d98ec5bd741c6e91956d1ecf1ac07e30fc7376a0563d440af6068ebe3ad"
INDICES = "e151604948e2263cea38970cc0328dadda5789c75429abfd97f6cbcb71288747"
COLUMNS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")+["AA","AB","AC","AD","AE"]


def handoff():
    _,meta = study808()
    checked(ROOT/"prefix.md",BPLAN)
    checked(REPO/"docs/repeat_systems_redistribution_header_prefix_plan.md",BPLAN)
    note = json.loads(checked(ROOT/"metadata/indices.json",INDICES))
    expected = list(range(30))
    expected.insert(14,57530)
    require(note["status"]=="inspected" and note["ranges"]==meta["ranges"]
            and note["cells"]==dict(zip(COLUMNS,expected,strict=True))
            and note["strings_member"]==[3002,172414,8,6],"Incorrect stage A handoff")
    return meta,note


def contiguous(blob,ids):
    """Stop at the exact end tag of the 30th header. No event handler for later strings."""
    require(list(ids)==list(range(30)),"Only contiguous first-row indices")
    parser = ParserCreate(namespace_separator="|")
    parser.SetReparseDeferralEnabled(False)
    values,stack,parts = [],[],[]
    def capture(text):
        require(len(parts)<256 and len(text)<=256,"Oversize text")
        parts.append(text)
    def start(tag,attrs):
        key = tag.rsplit("|",1)[-1]
        require(len(stack)<3 and key==("sst","si","t")[len(stack)],"Unsupported text structure")
        stack.append(key)
        if key=="t":
            require(len(values) in ids and not parts,"Non-header string")
            parser.CharacterDataHandler = capture
    def end(tag):
        parser.CharacterDataHandler = None
        if stack.pop()=="si":
            value = "".join(parts)
            require(0<len(value)<=256,"Empty or oversize header")
            values.append(value)
            parts.clear()
    def reject(*args):
        raise ValueError("Unexpected document type")
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.StartDoctypeDeclHandler = reject
    inflater = zlib.decompressobj(-15)
    digest = sha256()
    for _ in range(65536):
        byte = inflater.decompress(blob,1)
        require(byte,"Truncated shared-string prefix")
        blob = inflater.unconsumed_tail
        digest.update(byte)
        parser.Parse(byte,False)
        if len(values)==30:
            return values,digest.hexdigest()
    raise ValueError("Shared header output too long")


def stage_b():
    meta,record = handoff()
    path = ROOT/"metadata/prefix.json"
    require(not path.exists(),"Already inspected")
    ranges = []
    try:
        labels = {STRINGS:record["strings_member"]}
        block = prior.prefix(remote(meta,ranges),labels,STRINGS)
        refs = [record["cells"][key] for key in COLUMNS if key!="O"]
        values,digest = contiguous(block,refs)
        values.insert(14,None)
        note = dict(status="inspected",header=values,strings_sha256=digest)
    except Exception as exc:
        note = dict(status="unresolved",error=type(exc).__name__)
    with path.open("x") as stream:
        print(json.dumps(dict(ranges=ranges,**note),indent=2),file=stream)


PREFIX = "484cad926e6fec9547a0fcab9b5c30f47d65f5b1b3c46f5dd60c5b0857606fd9"


def assign(names,selected,header):
    """Match every legible sample to a unique filename stem. Never assign the unverified cell."""
    require(len(header)==31 and header[0]=="ENSEMBL" and header[14] is None
            and len(set(header))==31 and len(names)==30,"Incomplete technical header")
    aliases = {label.replace("_","."):gsm for gsm,label in names.items()}
    require(len(aliases)==30 and set(header[1:])-{None}<=set(aliases),"Ambiguous sample names")
    columns = {aliases[label]:i for i,label in enumerate(header) if i and i!=14}
    require(len(columns)==29 and len(selected)==len({r["gsm"] for r in selected})==12,
            "Incomplete assignments")
    slots = set()
    for row in selected:
        gsm,arm,fraction,rep = (row[key] for key in ("gsm","arm","fraction","rep"))
        require(arm in ("control","treated") and fraction in ("input","poly") and rep in (1,2,3),
                "Unknown target")
        day,kind,letter = "D0" if arm=="control" else "D20","HP" if fraction=="poly" else "TotRNA","ABC"[rep-1]
        require(gsm in columns and row["alias"]==names[gsm]==f"{letter}_{day}_{kind}"
                and row["title"]==f"hiPSCs_{day}_{kind}_rep{letter}","Unverified selected sample")
        slots.add((arm,fraction,rep))
    require(len(slots)==12,"Incomplete contrast")
    return columns


def issue():
    original,_ = study808()
    _,refs = handoff()
    strings = json.loads(checked(ROOT/"metadata/prefix.json",PREFIX))
    require(strings["status"]=="inspected" and len(strings["ranges"])==3,"Missing string evidence")
    sites = original["sites"]
    leuven = sites["Leuven"]
    names = prior.ledger(prior.ROOT)["Leuven"]["identities"]
    labels = strings["header"]
    columns = assign(names,leuven["samples"],labels)
    for row in leuven["samples"]:
        i = columns[row["gsm"]]
        row.update(column=i,label=labels[i])
    leuven.update(all_columns=columns,original_reason=leuven.pop("reason"))
    file = leuven["files"][NAME]
    original_inspection = {key:file.pop(key) for key in ("error","reason","status")}
    leuven["files"][NAME].update(
        status="designated_only",original_inspection=original_inspection,
        format="xlsx",sheet=SHEET,header=labels,header_sha256=refs["header_sha256"],
        shared_ids=[refs["cells"][key] for key in COLUMNS],directory_sha256=refs["directory_sha256"],
        strings_sha256=strings["strings_sha256"],string_ranges=strings["ranges"])
    for site,entry in sites.items():
        annotations = [0,13] if site=="Brown" else [0]
        selected = {row["gsm"]:row["column"] for row in entry["samples"]}
        excluded = sorted(set(range(14 if site=="Brown" else 31))-set(selected.values())-set(annotations))
        require(len(selected)==len(set(selected.values()))==12 and
                (excluded==[] if site=="Brown" else len(excluded)==18 and 14 in excluded),
                "Incorrect exclusions")
        entry.update(original_status=entry["status"],status="ready",annotations=annotations,
                     selected_columns=selected,excluded_columns=excluded,
                     unresolved_columns=[] if site=="Brown" else [14])
    methods = ("scripts/systems_redistribution_header.py","tests/test_systems_redistribution_header.py")
    return dict(study=810,plan=PLAN,prefix_plan=BPLAN,prior=DESIGN,archive=ARCHIVE,column_base=0,
                indices=INDICES,prefix=PREFIX,code={p:sha256((REPO/p).read_bytes()).hexdigest() for p in methods},
                sites=sites)


if __name__=="__main__":
    print(json.dumps(issue(),indent=2,sort_keys=True,allow_nan=False))
