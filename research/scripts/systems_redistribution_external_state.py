"""Study 814. Authenticated count readers for the two registered differentiation panels."""
import csv
import io
import re
import time
from urllib.request import build_opener, Request
import zipfile

from defusedxml import ElementTree as xml
import numpy as np

from scripts import systems_oxygen_roster as roster
from scripts import systems_redistribution_external_drug as drug
from scripts import systems_redistribution_reader as reader
from scripts import systems_serum_roster as serum
from scripts.systems_redistribution_acquisition import NoRedirect, digest, transfer, write
from scripts.systems_serum_reader import BASE, REPO, number, receipt, require, safe, unpack
from scripts.systems_serum_reader import digest as byte_digest


ROOT = BASE/"2026-12-18-systems-redistribution-external-state"
PLAN = "7bf8ab0990eac5d46a9ac380460e7f055de4e110cc198638dde234589042c95d"
DESIGN = "a05445b9c38afcd12ca112df8bf2dc08d670f4e6300eb2e35b2c4066767c8ff1"
CODE = ("docs/repeat_systems_redistribution_external_state_plan.md",
        "scripts/systems_redistribution_external_state.py","tests/test_systems_redistribution_external_state.py",
        "scripts/systems_redistribution_external_drug.py","scripts/systems_redistribution_acquisition.py",
        "scripts/systems_redistribution_reader.py","scripts/systems_hacat_reader.py",
        "scripts/systems_oxygen_roster.py","scripts/systems_serum_reader.py",
        "scripts/systems_serum_roster.py","results/systems_redistribution_header_issued.json")
REPS = {"Brown":3,"Leuven":3}
SITES = tuple(REPS)
MIN_GENES, MIN_CHROMOSOMES = 10000, 20
SHEET, STRINGS = "xl/worksheets/sheet1.xml", "xl/sharedStrings.xml"
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")+["AA","AB","AC","AD","AE"]


def stamp():
    return {key:digest(safe(REPO,key)) for key in CODE}


def specification():
    """Check all four arms against GSM and physical columns independently."""
    ledger = receipt(safe(REPO,CODE[-1]),DESIGN)
    require(ledger["study"]==810 and ledger["column_base"]==0 and set(ledger["sites"])==set(SITES),
            "Wrong assignment ledger")
    identities, specs = set(), {}
    for site in SITES:
        brown = site=="Brown"
        panel = ledger["sites"][site]
        [(filename,meta)] = panel["files"].items()
        url = meta["url"]
        series = "GSE114222" if brown else "GSE173106"
        require(panel["status"]=="ready" and panel["series"]==series and panel["units"]=="counts"
                and url==f"https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:-3]}nnn/{series}/suppl/{filename}"
                and panel["annotations"]==([0,13] if brown else [0])
                and panel["unresolved_columns"]==([] if brown else [14]),"Unexpected source")
        if brown:
            require(meta["header"][0]=="#geneid" and meta["header"][-1]=="description"
                    and meta["delimiter"]=="\t" and len(meta["header"])==14,"Changed Brown layout")
            brown_line(meta)
        else:
            require(meta["header"][0]=="ENSEMBL" and len(meta["header"])==31 and meta["header"][14] is None
                    and meta["sheet"]==SHEET and meta["shared_ids"]==[*range(14),57530,*range(14,30)],
                    "Changed Leuven layout")
        slots = {}
        for row in panel["samples"]:
            arm = ("control","treated").index(row["arm"])
            poly = ("input","poly").index(row["fraction"])
            j = row["rep"]-1
            if brown:
                gsm,col = 3138102+6*arm+2*j-poly,1+6*arm+3*poly+j
            else:
                gsm,col = 5259800+18*arm+2*j+poly,16+9*arm-15*poly+j
            ids = {row[k] for k in ("gsm","biosample","experiment","run")}
            require(len(ids)==4 and identities.isdisjoint(ids) and row["file"]==filename
                    and row["gsm"]==f"GSM{gsm}" and row["column"]==panel["selected_columns"][row["gsm"]]==col
                    and meta["header"][col]==row["label"] and (arm,poly,j) not in slots,
                    "Incorrect slot or repeated specimen")
            slots[arm,poly,j] = col
            identities.update(ids)
        excluded = set(range(len(meta["header"])))-set(panel["annotations"])-set(slots.values())
        require(set(slots)==set(np.ndindex(2,2,3)) and panel["excluded_columns"]==sorted(excluded),
                "Incorrect exclusions")
        specs[url] = dict(meta,site=site,slots=tuple(slots[key] for key in np.ndindex(2,2,3)))
    require(len(specs)==2,"Mixed sources")
    return specs


def authenticate(body,spec,*,synthetic):
    require(isinstance(body,bytes) and 0<len(body)<=16<<20,"Unexpected payload")
    if not synthetic:
        require(len(body)==spec["size"],"Unexpected source length")
        for record in spec["ranges"]+spec.get("string_ranges",[]):
            start,n = record["offset"],record["length"]
            require(byte_digest(body[start:start+n])==record["sha256"],"Changed frozen byte range")
    return dict(size=len(body),modified=spec["modified"],sha256=byte_digest(body))


def brown_line(spec):
    line = ("\t".join(spec["header"])+"\r\n").encode()
    require(byte_digest(line)==spec["header_sha256"],"Changed first line")
    return line


def brown_counts(body,spec):
    stream = io.BytesIO(unpack(body))
    require(stream.readline()==brown_line(spec),"Unexpected Brown header")
    keys,counts = [],[]
    for raw in stream:
        fields = raw.decode("utf-8").rstrip("\r\n").split("\t")
        require(len(fields)==14 and b"\x00" not in raw and all("\r" not in v for v in fields),
                "Invalid TSV width or text")
        keys.append(fields[0].strip())
        counts.append([number(fields[k],True) for k in spec["slots"]])
    for start in (0,1):
        require(len(keys)<=1 or not all(k==str(j) for j,k in enumerate(keys,start)),"Possible row counter")
    return keys,counts


def elements(book,member,local):
    with book.open(member) as source:
        for _,node in xml.iterparse(source,events=("end",),forbid_dtd=True):
            if node.tag.rsplit("}",1)[-1]==local:
                yield node
                node.clear()


def scalar(cell,kind):
    require(cell.get("t","n")==kind and len(cell)==1 and cell[0].tag.rsplit("}",1)[-1]=="v"
            and cell[0].text,"Expected one literal value")
    text = cell[0].text
    if kind=="s":
        require(re.fullmatch(r"[0-9]{1,9}",text),"Invalid shared-string reference")
        return int(text)
    return number(text,True)


def leuven_counts(body,spec):
    """Only materialize selected counts. Never interpret the excluded header or column O."""
    selected = [LETTERS[i] for i in spec["slots"]]
    keys,counts = [],[]
    with zipfile.ZipFile(io.BytesIO(body)) as book:
        names = book.namelist()
        require(len(names)==len(set(names))<=200 and STRINGS in names
                and [k for k in names if re.fullmatch(r"xl/worksheets/[^/]+\.xml",k)]==[SHEET]
                and sum(info.file_size for info in book.infolist())<=256<<20,"Invalid workbook members")
        for info in book.infolist():
            name = info.filename
            require(not (info.flag_bits&1 or name.startswith("/") or "\\" in name or ".." in name.split("/")
                         or ":" in name) and info.compress_type in (0,8),"Unsafe workbook")
        for n,row in enumerate(elements(book,SHEET,"row"),1):
            require(row.get("r")==str(n) and n<=200000,"Missing or repeated row address")
            cells = {}
            for cell in row:
                address = re.fullmatch(r"([A-Z]{1,2})([1-9][0-9]*)",cell.get("r",""))
                require(address and address[2]==str(n) and address[1] in LETTERS and address[1] not in cells
                        and cell.tag.rsplit("}",1)[-1]=="c","Invalid cell address")
                cells[address[1]] = cell
            if n==1:
                require(len(cells)==31 and [scalar(cells[k],"s") for k in LETTERS]==spec["shared_ids"],
                        "Changed workbook header")
                continue
            require("A" in cells and all(key in cells for key in selected),"Missing selected cell")
            i = scalar(cells["A"],"s")
            require(i not in spec["shared_ids"],"Key refers to a header")
            keys.append(i)
            counts.append([scalar(cells[key],"n") for key in selected])
        require(keys,"Empty worksheet")
        # Only the annotation key references and 30 known header strings are eligible.
        wanted = set(keys)|set(range(30))
        strings = {}
        for i,node in enumerate(elements(book,STRINGS,"si")):
            if i in wanted:
                require(len(node)==1 and node[0].tag.rsplit("}",1)[-1]=="t","Ambiguous text cell")
                strings[i] = node[0].text or ""
        require(strings.keys()==wanted and all(strings[i]==label for i,label in
                zip(spec["shared_ids"],spec["header"],strict=True) if label is not None),"Changed label or key")
    return [strings[i].strip() for i in keys],counts


def parse_table(body,spec,ref,dictionary):
    if spec["site"]=="Brown":
        keys,counts = brown_counts(body,spec)
        mapping,report = drug.nyu_match(keys,[""]*len(keys),ref,dictionary)
    else:
        keys,counts = leuven_counts(body,spec)
        mapping,report = reader.match(keys,[""]*len(keys),ref)
        # Keep duplicate vetoes from malformed labels but grant only exact Ensembl IDs.
        for i,row in list(mapping.items()):
            if not serum.STABLE.fullmatch(keys[row]):
                del mapping[i]
                report["mapped"] -= 1
                mode = roster.identify(keys[row],ref)[0]
                report["identifiers"][mode] -= 1
                report["rejected"]["wrong_namespace"] = report["rejected"].get("wrong_namespace",0)+1
    values = np.full((len(ref.genes),2,2,3),np.nan)
    values[list(mapping)] = np.asarray(counts)[list(mapping.values())].reshape(-1,2,2,3)
    diagnostics = dict(complete=len(mapping),absent=len(ref.genes)-len(mapping),assignment=report)
    return dict(genes=np.asarray(ref.genes),values=values,diagnostics=diagnostics)


def common_axis(packets,ref):
    require(set(packets)==set(SITES),"Both cohorts required")
    n = len(ref.genes)
    require(n==len(set(ref.genes))==len(ref.chromosome),"Ambiguous reference")
    shared = np.ones(n,dtype=bool)
    for site,reps in REPS.items():
        packet = packets[site]
        counts = packet["values"]
        require(np.array_equal(packet["genes"],ref.genes)
                and counts.shape==(n,2,2,reps) and counts.dtype==np.float64,"Unexpected axes")
        present = np.isfinite(counts).all(axis=(1,2,3))
        require(np.isnan(counts[~present]).all(),"Partially missing or infinite measurements")
        observed = counts[present]
        require((observed>=0).all() and (observed<2**53).all()
                and np.array_equal(observed,np.floor(observed)),"Invalid count")
        shared &= present
    common = np.flatnonzero(shared).astype(np.int64)
    require(len(common)>=MIN_GENES and len(set(np.asarray(ref.chromosome)[common]))>=MIN_CHROMOSOMES,
            "Insufficient shared coverage")
    return common


def preflight(pins):
    require(set(pins)=={"814","812","813"},"Incomplete freeze")
    for study,tag in (("814","state"),("812","predictions"),("813","assessment")):
        folder = ROOT.with_name("2026-12-18-systems-redistribution-external-"+tag)
        require(digest(safe(folder,"frozen.sha256"))==pins[study],"Changed freeze")
    frozen = {}
    for line in (ROOT/"frozen.sha256").read_text().splitlines():
        pin,name = line.split("  ",1)
        require(name not in frozen and digest(safe(ROOT,name))==pin,"Changed member")
        frozen[name] = pin
    code = stamp()
    require(all(frozen.get("repo/"+key)==pin for key,pin in code.items())
            and code[CODE[0]]==frozen.get("plan.md")==PLAN and code[CODE[-1]]==DESIGN,"Changed procedure")
    return specification()


def issue(root,packets,ref,pins,*,synthetic):
    require(synthetic==(root.resolve()!=ROOT),"Unexpected release directory")
    common = common_axis(packets,ref)
    private,folder = root/"private",root/"issued"
    folder.mkdir(mode=0o700)
    files = {}
    for site in SITES:
        raw = packets[site]["values"][common]
        path = folder/(site+".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream,common=common,raw=raw)
        with np.load(path,allow_pickle=False) as saved:
            require(set(saved)=={"common","raw"} and np.array_equal(saved["common"],common)
                    and np.array_equal(saved["raw"],raw),"Serialized packet mismatch")
        files[path.name] = digest(path)
    write(private/"diagnostics.json",{site:packets[site]["diagnostics"] for site in SITES})
    with (private/"SHA256SUMS").open("x") as stream:
        for path in sorted(private.iterdir()):
            if path.name!="SHA256SUMS":
                print(digest(path),path.name,sep="  ",file=stream)
    if not synthetic:
        preflight(pins)
    return write(folder/"issued.json",dict(study=814,plan=PLAN,design=DESIGN,code=stamp(),synthetic=synthetic,
                 lock=pins["814"],locks={k:pins[k] for k in ("812","813")},files=files))


def preserve(root,bodies,pins,*,synthetic):
    require(synthetic==(root.resolve()!=ROOT) and not (root/"issued").exists(),"Wrong destination")
    specs = specification() if synthetic else preflight(pins)
    require(set(bodies)==set(specs),"Unexpected physical sources")
    sources = {url:authenticate(bodies[url],spec,synthetic=synthetic) for url,spec in specs.items()}
    private = root/"private"
    private.mkdir(mode=0o700)
    write(private/"sources.json",dict(locks=pins,sources=sources,synthetic=synthetic))
    saved = {}
    for url,body in bodies.items():
        path = private/url.split("/")[-1]
        with path.open("xb") as stream:
            stream.write(body)
        saved[url] = path.read_bytes()
        require(authenticate(saved[url],specs[url],synthetic=synthetic)==sources[url],"Raw member changed")
    ref = roster.reference()
    with serum.HGNC.open(encoding="utf-8") as stream:
        dictionary = drug.aliases(ref,csv.DictReader(stream,delimiter="\t"))
    packets = {}
    for url,spec in specs.items():
        packets[spec["site"]] = parse_table(saved[url],spec,ref,dictionary)
    return issue(root,packets,ref,pins,synthetic=synthetic)


def release(pins,*,authorized=False):
    """Call only after separate authorization and receipt of all three manifest digests."""
    require(authorized is True,"Separate acquisition instruction required")
    specs = preflight(pins)
    require(not (ROOT/"private").exists() and not (ROOT/"issued").exists(),"Existing acquisition")
    roster.reference()
    opener = build_opener(NoRedirect())
    bodies = {}
    for url,meta in specs.items():
        request = Request(url,headers={"Accept-Encoding":"identity","User-Agent":"VirtualCell-study814/1"})
        time.sleep(.65)
        with opener.open(request,timeout=180) as response:
            bodies[url] = transfer(response,url,meta)
    return preserve(ROOT,bodies,pins,synthetic=False)
