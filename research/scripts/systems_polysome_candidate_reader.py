"""Study 835. Frozen input-to-polysome count reader. No writing or scoring."""
import re
from urllib.request import build_opener, Request

import numpy as np

from scripts import systems_oxygen_roster as roster
from scripts import systems_serum_roster as serum
from scripts import systems_redistribution_reader as reader
from scripts.systems_redistribution_acquisition import NoRedirect, transfer
from scripts.systems_serum_reader import REPO, digest, receipt, require, rows, safe, unpack


PLAN = "47a54ed0ab40c0cb159a758bd3bcc54f740f11ab3e80dd4b7331a39eb5b111b0"
DESIGN = "results/systems_polysome_candidate_issued.json"
DESIGN_PIN = "b2c86e8d76b33c2f458a6d3adcf8a0980017a27533427bea0edc4e7e6b0b3c8c"
CODE = ("docs/repeat_systems_polysome_candidate_reader_plan.md",
        "scripts/systems_polysome_candidate_reader.py","tests/test_systems_polysome_candidate_reader.py",
        "scripts/systems_redistribution_acquisition.py","scripts/systems_redistribution_reader.py",
        "scripts/systems_oxygen_roster.py","scripts/systems_serum_roster.py",
        "scripts/systems_serum_reader.py","scripts/systems_hacat_reader.py",DESIGN)
REPS = {"Tohoku":2,"Curitiba":3,"CuritibaO":3}
ARMS = {"Tohoku":{"cycloleucine":"Tohoku"},
        "Curitiba":{"adipogenesis":"Curitiba","osteogenesis":"CuritibaO"}}
COUNT = re.compile(r"[0-9]{1,16}")


def stamp():
    return {path:digest(safe(REPO,path).read_bytes()) for path in CODE}


def specification():
    """Bind all 44 physical columns, including explicit exclusions, before reading any counts."""
    design = receipt(safe(REPO,DESIGN),DESIGN_PIN)
    specs = design["sites"]
    require(design["study"]==832 and design["eligible"] and set(specs)==set(ARMS)
            and design["minimum_genes"]==10000 and design["minimum_chromosomes"]==20,
            "Unexpected study or coverage gate")
    seen = set()
    for site,spec in specs.items():
        japanese = site=="Tohoku"
        width,offset,series,host = ((9,1,"GSE201299","https://ftp.ncbi.nlm.nih.gov/geo/rnaseq_counts/")
                                   if japanese else (38,2,"E-MTAB-6298","https://ftp.ebi.ac.uk/"))
        header = spec["header"]
        require(spec["series"]==series and spec["url"].startswith(host)
                and spec["size"]==(430321 if japanese else 6088367)
                and spec["delimiter"]=="\t" and len(set(header))==len(header)==width
                and header[:offset]==(["GeneID"] if japanese else ["Gene ID","Gene Name"]),
                "Changed assay source")
        reader.header_line(spec)
        positions = {}
        for row in spec["slots"]:
            arm,fraction,k = row["arm"],row["fraction"],row["rep"]
            slot = arm,fraction,k
            col = row["column"]
            ids = {row[key] for key in ("run","experiment","sample")}
            label = row["library_name" if japanese else "run"]
            allowed = ["input","poly"] if japanese else ["input","poly","free","monosome"]
            use = "primary" if arm!="osteogenesis" else "sensitivity"
            require(len(ids)==3 and seen.isdisjoint(ids) and offset<=col<width and header[col]==label
                    and slot not in positions and 1<=k<=REPS[site] and fraction in allowed
                    and arm in {"control",*ARMS[site]} and (japanese or row["donor"]==("TL01","TL02","TL10")[k-1])
                    and row["use"]==(use if fraction in ("input","poly") else "excluded"),
                    "Overlapping or inconsistent sample")
            seen.update(ids)
            positions[slot] = col
        require(set(positions.values())==set(range(offset,width)),"Incomplete physical table")
        spec["columns"] = {panel:tuple(positions[condition,fraction,k] for condition in ("control",arm)
                           for fraction in ("input","poly") for k in range(1,REPS[panel]+1))
                           for arm,panel in ARMS[site].items()}
    return specs


def decode(site,body,spec):
    require(type(body) is bytes and len(body)==spec["size"],"Unexpected physical size")
    offset = 0
    for block in spec["ranges"]:
        end = offset+block["consumed"]
        require(digest(body[offset:end])==block["consumed_sha256"],"Changed prefix")
        offset = end
    table = unpack(body) if site=="Tohoku" else body
    header = reader.header_line(spec)
    require(table.startswith(header) and len(table)>len(header),"Changed technical header or empty table")
    return table


def fetch(site):
    """Call only from an independently authorized release. Never persist bytes here."""
    specs = specification()
    require(site in specs,"Expected one of the two physical sources")
    spec = specs[site]
    url = spec["url"]
    request = Request(url,headers={"Accept-Encoding":"identity"})
    with build_opener(NoRedirect()).open(request,timeout=90) as response:
        require(response.headers.get_all("ETag",[])==([spec["etag"]] if spec["etag"] else []),
                "Changed entity tag")
        body = transfer(response,url,spec)
    decode(site,body,spec)
    return body


def integer(text):
    require(COUNT.fullmatch(text) and int(text)<2**53,"Expected exact unsigned integer")
    return int(text)


def match(site,keys,names,ref):
    if site=="Tohoku":
        for start in (0,1):
            require(len(keys)<=1 or not all(v==str(i) for i,v in enumerate(keys,start)),
                    "Possible row numbers instead of Entrez keys")
    # Count malformed and versioned duplicate claims before restricting to the source ID type.
    mapping,_ = reader.match(keys,names,ref)
    kind = roster.ENTREZ if site=="Tohoku" else serum.STABLE
    return {i:j for i,j in mapping.items() if kind.fullmatch(keys[j])}


def parse(site,table,spec,ref):
    """Only registered input and polysome measurements enter a packet."""
    keys,names = [],[]
    columns = spec["columns"]
    values = {panel:[] for panel in columns}
    for fields in rows(table,spec["header"]):
        keys.append(fields[0])
        names.append(fields[1] if site=="Curitiba" else "")
        for panel,selected in columns.items():
            values[panel].append([integer(fields[k]) for k in selected])
    return match(site,keys,names,ref),values


def shared(left,right,ref):
    common = np.array(sorted(left.keys() & right.keys()),dtype=np.int64)
    require(len(common)>=10000 and len({ref.chromosome[i] for i in common})>=20,
            "Insufficient shared gene or chromosome coverage")
    return common


def read(bodies):
    """Pure offline processing of the two exact objects on a shared coding-gene axis."""
    specs = specification()
    require(isinstance(bodies,dict) and set(bodies)==set(specs),"Both sources required")
    tables = {site:decode(site,bodies[site],spec) for site,spec in specs.items()}
    ref = roster.reference()
    parsed = {site:parse(site,tables[site],spec,ref) for site,spec in specs.items()}
    # Curitiba's two contrasts share one physical gene inventory and the same controls.
    common = shared(parsed["Tohoku"][0],parsed["Curitiba"][0],ref)
    packets = {}
    for mapping,values in parsed.values():
        for panel,counts in values.items():
            matrix = np.asarray([counts[mapping[i]] for i in common],dtype=np.float64)
            packets[panel] = dict(common=common.copy(),raw=matrix.reshape(len(common),2,2,REPS[panel]))
    require(set(packets)==set(REPS) and np.array_equal(packets["Curitiba"]["raw"][:,0],
            packets["CuritibaO"]["raw"][:,0]),"Inconsistent panel release")
    return packets
