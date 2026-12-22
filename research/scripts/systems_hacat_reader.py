"""Study 782. Decode only enrolled HaCaT sample columns in coding atlas order."""
from collections import Counter
import csv
import io

import numpy as np

from scripts import systems_oxygen_roster as roster
from scripts import systems_serum_roster as serum
from scripts.systems_serum_reader import REPO, digest, number, receipt, require, unpack


DESIGN = "results/systems_hacat_design_issued.json"
DESIGN_PIN = "48b34717d8feb5055bf505d9f8ba076184c0f216f6a07f1caa2c834d934394d6"
SITES = ("Nanyang","Emory")


def match(identifiers, symbols, ref, entrez=None):
    """Match identifiers before inspecting any measurements or resolving annotations."""
    keys = serum.vector(identifiers)
    names = serum.vector(symbols)
    ids = serum.vector(entrez) if entrez is not None else ['']*len(keys)
    # A compound or malformed ID can veto a putative duplicate, never assign a gene.
    claims = Counter(i for key in keys for i in roster.collisions(key,ref))
    selected, rejected, modes = {}, Counter(), Counter()
    for row,(key,name,secondary) in enumerate(zip(keys,names,ids,strict=True)):
        mode, i = roster.identify(key,ref)
        if i is None:
            rejected["unsupported_id"] += 1
        elif claims[i] != 1:
            rejected["repeated_id"] += 1
        elif not roster.agrees(name,i,ref):
            rejected["name_conflict"] += 1
        elif secondary not in serum.MISSING and ref.entrez.get(secondary) != i:
            rejected["entrez_conflict"] += 1
        elif ref.chromosome[i] not in roster.CHROMOSOMES:
            rejected["chromosome"] += 1
        else:
            selected[i] = row
            modes[mode] += 1
    return selected, dict(input=len(keys), mapped=len(selected), identifiers=dict(modes),
                          rejected=dict(rejected))


def specification():
    """Verify every file and sorted sample assignment using only 781 technical metadata."""
    report = receipt(REPO/DESIGN,DESIGN_PIN)
    require(report["study"]==781 and report["column_base"]==0 and set(report["sites"])==set(SITES),
            "Unexpected design")
    specs = {site:{} for site in SITES}
    for site,series,units in (("Nanyang","GSE202512","FPKM"),("Emory","GSE279122","counts")):
        panel = report["sites"][site]
        require(panel["status"]=="ready" and panel["series"]==series and panel["units"]==units,
                "Unresolved or changed laboratory")
        slots = set()
        for sample in panel["samples"]:
            state = ("control","EGF").index(sample["arm"])
            i = int(sample["rep"])-1
            slot = state,i
            record = panel["files"][sample["file"]]
            url = record["url"]
            expected = 6123353 + 3*state + i if site=="Nanyang" else 8561792 + 4*i + state
            require(i in range(3) and slot not in slots and sample["gsm"]=="GSM"+str(expected)
                    and url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/")
                    and url.split("/")[-1]==sample["file"],"Sample assignment mismatch")
            meta = specs[site].setdefault(url,dict(record,slots={},gsm={}))
            col = sample["column"]
            label = "FPKM" if site=="Nanyang" else sample["title"]
            require(meta["header"][col]==label and col not in meta["slots"].values(),
                    "Column mismatch")
            meta["slots"][slot] = col
            meta["gsm"][slot] = sample["gsm"]
            slots.add(slot)
        require(len(slots)==6 and len(specs[site])==(6 if site=="Nanyang" else 1),
                "Incomplete assay")
    return specs


def header_line(meta):
    line = ("\t".join(meta["header"])+"\n").encode()
    require(digest(line)==meta["header_sha256"],"Inconsistent header receipt")
    return line


def decoded(raw,meta,strict):
    """Allow small synthetic bodies in parsing. Require source size for authentication."""
    if strict:
        require(isinstance(raw,bytes) and len(raw)==meta["size"],"Unexpected compressed size")
    table = unpack(raw)
    line = header_line(meta)
    require(table.startswith(line) and len(table)>len(line),"Unexpected header or no rows")
    return table


def authenticate_member(site,url,body):
    """Check a single acquisition and bind the as-yet-unseen body to its digests."""
    require(site in SITES,"Unknown site")
    inventory = specification()[site]
    require(url in inventory,"Unassigned source")
    meta = inventory[url]
    table = decoded(body,meta,True)
    return dict(size=len(body),modified=meta["modified"],sha256=digest(body),decoded_sha256=digest(table))


def authenticate(site,payloads):
    require(site in SITES and set(payloads)==set(specification()[site]),"Source mismatch")
    result = {url:authenticate_member(site,url,raw) for url,raw in payloads.items()}
    require(len({record["decoded_sha256"] for record in result.values()})==len(payloads),
            "Repeated member")
    return result


def read_table(site,meta,table,ref):
    """Treat unused annotations and excluded samples as opaque fields."""
    emory = site=="Emory"
    width = len(meta["header"])
    minimum = width if emory else 6
    stream = io.TextIOWrapper(io.BytesIO(table),encoding="utf-8",newline="")
    next(stream)  # Already checked against the exact header.
    ids, names, secondary, cells = [], [], [], []
    try:
        for line in stream:
            require("\x00" not in line and minimum <= line.count("\t")+1 <= width,
                    "Unexpected width or NUL")
            fields = next(csv.reader([line],delimiter="\t",strict=True))
            require(len(fields)==line.count("\t")+1,"Quoted field crosses a tab")
            ids.append(fields[0])
            names.append(fields[2 if emory else 5])
            if emory:
                secondary.append(fields[1])
            cells.append([number(fields[k],emory) for k in meta["slots"].values()])
    except csv.Error:
        raise ValueError("Invalid TSV") from None
    mapping, diagnostics = match(ids,names,ref,secondary if emory else None)
    return mapping, diagnostics, np.asarray(cells,dtype=np.float64)


def parse_site(site,payloads):
    """Map all measured slots into coding atlas order. Authenticate real sources separately."""
    require(site in SITES,"Unknown site")
    inventory = specification()[site]
    require(set(payloads)==set(inventory),"Source mismatch")
    ref = roster.reference()
    values = np.full((len(ref.genes),2,3),np.nan)
    assigned = np.zeros(len(ref.genes),dtype=int)
    seen, files = set(), {}
    for url,meta in inventory.items():
        table = decoded(payloads[url],meta,False)
        pin = digest(table)
        require(pin not in seen,"Repeated member")
        seen.add(pin)
        mapping, diagnostics, cells = read_table(site,meta,table,ref)
        files[url] = diagnostics
        genes, rows = list(mapping), list(mapping.values())
        assigned[genes] += len(meta["slots"])
        for column,(state,i) in enumerate(meta["slots"]):
            values[genes,state,i] = cells[rows,column]
    summary = dict(input_files=len(files),files=files,complete=int((assigned==6).sum()),
                   partial=int(((assigned>0)&(assigned<6)).sum()),absent=int((assigned==0).sum()))
    return dict(genes=np.asarray(ref.genes),values=values,diagnostics=summary)
