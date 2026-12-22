"""Study 671. Validate the joint forecast freeze and inspect only leading textual headers."""
from io import BytesIO
import json
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from scripts.systems_karolinska_protein import ASSESSMENT, INVENTORY, PLAN, RNA, RNA_RECEIPT
from scripts.systems_tgfb_reference import ROOT, require, sha


ISSUE_PLAN = "2d39c7544be034c2a40100356b197693ba2880c59629fecdb0f7b2f6b39b384c"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def require_joint(record,predictions,issue):
    entries=record["forecasts"]
    require(record["study"]==668 and record["method"]=="reliability" and record["plan"]==ISSUE_PLAN
            and set(entries)=={"Boston","EMBL","Turku"},"Incomplete or wrong joint lock")
    require(entries["Turku"]==dict(forecasts=predictions,issue=issue,response=RNA,rna=16480),
            "Wrong forecast or RNA release")


def preflight(analyses,pin):
    """The coordinator supplies the joint SHA-256 after permission, before any assay I/O."""
    run=analyses/"2026-12-18-systems-reliability"
    lock=run/"forecast_lock.json"
    require(sha(lock)==pin,"Untrusted joint lock")
    forecast=run/"predict/Turku"
    require_joint(json.loads(lock.read_bytes()),sha(forecast/"protein.npz"),sha(forecast/"issued.json"))
    inventory=analyses/"2026-12-18-systems-protein-extension/turku.json"
    rna=analyses/"2026-12-18-systems-turku/inputs"
    links={inventory:INVENTORY,rna/"Turku.npz":RNA,rna/"Turku.json":RNA_RECEIPT,
           ROOT/"docs/repeat_systems_karolinska_protein_plan.md":PLAN,
           ROOT/"docs/repeat_systems_reliability_plan.md":ISSUE_PLAN,
           ROOT/"docs/repeat_systems_reliability_transfer_plan.md":ASSESSMENT}
    require(all(sha(path)==digest for path,digest in links.items()),"Changed release or plan")
    return json.loads(inventory.read_bytes())


def worksheet(book):
    tabs=ET.fromstring(book.read("xl/workbook.xml"))
    refs=ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    tab,=[x for x in tabs.findall(".//{*}sheet") if x.get("name")=="Proteomics_data"]
    path,=[r.get("Target") for r in refs if r.get("Id")==tab.get(RID)]
    return path.lstrip("/") if path.startswith("/") else "xl/"+path


def text_rows(blob):
    """Skip the rest of the sheet as soon as a nontext cell appears in a row."""
    leading=[]
    with ZipFile(BytesIO(blob)) as book:
        with book.open(worksheet(book)) as stream:
            extent=None
            for _,el in ET.iterparse(stream):
                tag=el.tag.split("}")[-1]
                if tag=="dimension":
                    extent=el.get("ref")
                if tag!="row":
                    continue
                require(extent=="A1:BH9908","Unexpected source dimensions")
                labelled=[c for c in el.findall("{*}c") if len(c)]
                if any(c.get("t")!="s" or c.find("{*}f") is not None for c in labelled):
                    break
                require(len(leading)<12 and int(el.get("r"))==len(leading)+1,"Ambiguous headers")
                leading.append({c.get("r").rstrip("0123456789"):int(c.findtext("{*}v")) for c in labelled})
        # The ZIP's string table is shared among tabs. Retain only the exact header indices.
        requested={v for row in leading for v in row.values()}
        words={}
        with book.open("xl/sharedStrings.xml") as stream:
            items=(el for _,el in ET.iterparse(stream) if el.tag.split("}")[-1]=="si")
            for pos,item in enumerate(items):
                if pos in requested:
                    words[pos]="".join(t.text or "" for t in item.findall(".//{*}t"))
                item.clear()
                if len(requested)==len(words):
                    break
        require(bool(requested) and set(words)==requested,"Missing label vocabulary")
        return [{k:words[v] for k,v in row.items()} for row in leading]
