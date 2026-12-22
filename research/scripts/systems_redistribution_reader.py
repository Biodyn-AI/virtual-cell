"""Study 795. Offline readers of the two frozen RNA redistribution layouts."""
import numpy as np

from scripts import systems_oxygen_roster as roster
from scripts.systems_hacat_reader import decoded, header_line as header_line, match
from scripts.systems_serum_reader import REPO, digest, number, receipt, require, rows


SITES = ("Colorado","Karolinska")
DESIGN = "results/systems_redistribution_design_issued.json"
DESIGN_PIN = "b6c37d00836b544f5353130ef088280d1e6580a1c738612efca0d4378e0bd938"


def specification():
    """Bind all counted columns to the exact 790 assignments and technical labels."""
    design = receipt(REPO/DESIGN,DESIGN_PIN)
    require(design["study"]==790 and design["column_base"]==0 and set(design["sites"])==set(SITES),
            "Wrong assignment ledger")
    names, specs = set(), {}
    for site,code,width in (("Colorado","GSE202227",44),("Karolinska","GSE239412",25)):
        panel = design["sites"][site]
        [(filename,meta)] = panel["files"].items()
        url = meta["url"]
        expected = ["ID","Gene"] if site=="Colorado" else ["geneID"]
        require(panel["status"]=="ready" and panel["series"]==code and panel["units"]=="counts"
                and url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/series/")
                and url.split("/")[-1]==filename and meta["delimiter"]=="\t"
                and meta["header"][:len(expected)]==expected and len(meta["header"])==width,
                "Unexpected assay or source")
        columns, gsm = {}, {}
        for sample in panel["samples"]:
            slot = (("control","treated").index(sample["arm"]),
                    ("input","poly").index(sample["fraction"]),sample["rep"]-1)
            col = sample["column"]
            ids = {sample[k] for k in ("gsm","biosample","experiment","run")}
            require(len(ids)==4 and names.isdisjoint(ids) and sample["file"]==filename
                    and slot not in columns and col not in columns.values()
                    and panel["all_columns"][sample["gsm"]]==col and len(expected)<=col<width
                    and meta["header"][col]==sample["label"],"Conflicting specimen or label")
            names.update(ids)
            columns[slot] = col
            gsm[slot] = sample["gsm"]
        require(set(columns)==set(np.ndindex(2,2,3)),"Incomplete contrast")
        specs[site] = {url:dict(meta,slots=columns,gsm=gsm)}
    return specs


def authenticate_member(site,url,body):
    """Check length, single-member gzip integrity and first line before pinning source hashes."""
    require(site in SITES,"Unknown laboratory")
    sources = specification()[site]
    require(url in sources,"Unregistered source")
    meta = sources[url]
    table = decoded(body,meta,True)
    return dict(size=len(body),modified=meta["modified"],sha256=digest(body),decoded_sha256=digest(table))


def authenticate(site,payloads):
    require(site in SITES and set(payloads)==set(specification()[site]),"Source mismatch")
    return {url:authenticate_member(site,url,body) for url,body in payloads.items()}


def parse_site(site,payloads):
    """Keep both panels on the full human atlas. Authenticate official bodies separately."""
    require(site in SITES,"Unknown laboratory")
    [(url,meta)] = specification()[site].items()
    require(set(payloads)=={url},"Source mismatch")
    table = decoded(payloads[url],meta,False)
    slots = list(np.ndindex(2,2,3))
    columns = [meta["slots"][slot] for slot in slots]
    identities, labels, counts = [], [], []
    for fields in rows(table,meta["header"]):
        identities.append(fields[0])
        labels.append(fields[1] if site=="Colorado" else "")
        counts.append([number(fields[k],True) for k in columns])
    # A row index could otherwise be mistaken for a sequence of valid Entrez IDs.
    if len(identities)>1:
        for first in (0,1):
            require(not all(v.strip()==str(i) for i,v in enumerate(identities,first)),
                    "Possible row counter instead of gene identifiers")
    ref = roster.reference()
    mapping, report = match(identities,labels,ref)
    values = np.full((len(ref.genes),2,2,3),np.nan)
    values[list(mapping)] = np.asarray(counts)[list(mapping.values())].reshape(-1,2,2,3)
    diagnostics = dict(input_files=1,files={url:report},complete=len(mapping),
                       partial=0,absent=len(ref.genes)-len(mapping))
    return dict(genes=np.asarray(ref.genes),values=values,diagnostics=diagnostics)
