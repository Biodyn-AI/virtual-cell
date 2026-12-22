"""Study 811. Three registered panels from two public count tables, after a triple freeze."""
from collections import Counter, defaultdict
import csv
import re
import time
from urllib.request import build_opener, Request

import numpy as np

from scripts import systems_oxygen_roster as roster
from scripts import systems_redistribution_reader as reader
from scripts import systems_serum_roster as serum
from scripts.systems_redistribution_acquisition import NoRedirect, digest, transfer, write
from scripts.systems_serum_reader import BASE, REPO, number, receipt, require, rows, safe
from scripts.systems_serum_reader import digest as byte_digest


ROOT = BASE/"2026-12-18-systems-redistribution-external-drug"
PLAN = "d89866911faa6e55949fd5960df56e03e9f2a7cd29f65c21fb38aba38628ef50"
DESIGN = "bcae2332fa24172b0c3ed083b84d9d2cc6df5ef9666b1c8d90974ce38225962f"
CODE = ("docs/repeat_systems_redistribution_external_drug_plan.md",
        "scripts/systems_redistribution_external_drug.py","tests/test_systems_redistribution_external_drug.py",
        "scripts/systems_redistribution_acquisition.py","scripts/systems_redistribution_reader.py",
        "scripts/systems_hacat_reader.py","scripts/systems_oxygen_roster.py","scripts/systems_serum_reader.py",
        "scripts/systems_serum_roster.py","results/systems_redistribution_selected_issued.json")
REPS = {"NYU":2,"MontrealC":3,"MontrealD":3}
SITES = tuple(REPS)
MIN_GENES, MIN_CHROMOSOMES = 10000, 20
TRANSCRIPT = re.compile(r"(uc[0-9]{3}[a-z]{3}|[NX][MR]_[0-9]+)(?:\.[0-9]+)?")


def stamp():
    return {key:digest(safe(REPO,key)) for key in CODE}


def specification():
    """Only the registered 32 columns can enter the reader. MontrealC and D share a URL."""
    ledger = receipt(safe(REPO,CODE[-1]),DESIGN)
    require(ledger["study"]==809 and ledger["column_base"]==0 and set(ledger["sites"])==set(SITES),
            "Wrong assignment ledger")
    identities, specs = set(), {}
    for site,n in REPS.items():
        panel = ledger["sites"][site]
        [(filename,meta)] = panel["files"].items()
        url = meta["url"]
        ny = site=="NYU"
        require(panel["status"]=="ready" and panel["original_status"]==("unresolved" if ny else "ready")
                and panel["units"]=="counts" and panel["series"]==("GSE159906" if ny else "GSE344859")
                and meta["delimiter"]=="\t" and len(meta["header"])==(14 if ny else 66)
                and url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/series/") and url.split("/")[-1]==filename,
                "Unexpected source")
        reader.header_line(meta)
        start = {"NYU":5,"MontrealC":30,"MontrealD":42}[site]
        selected = set(range(start,start+4*n))
        require(panel["annotations"]==([0,13] if ny else list(range(6)))
                and panel["excluded_columns"]==sorted(set(range(1,13) if ny else range(6,66))-selected),
                "Incorrect exclusions")
        columns = {}
        for sample in panel["samples"]:
            slot = (("control","treated").index(sample["arm"]),
                    ("input","poly").index(sample["fraction"]),sample["rep"]-1)
            col = sample["column"]
            ids = {sample[k] for k in ("gsm","biosample","experiment","run")}
            require(len(ids)==4 and identities.isdisjoint(ids) and sample["file"]==filename
                    and slot not in columns and panel["selected_columns"][sample["gsm"]]==col
                    and meta["header"][col]==sample["label"],"Conflicting specimen or label")
            identities.update(ids)
            columns[slot] = col
        require(set(columns)==set(np.ndindex(2,2,n)) and set(columns.values())==selected,"Missing sample")
        entry = specs.setdefault(url,dict(meta,slots={}))
        require(all(entry[k]==v for k,v in meta.items()),"Conflicting shared table")
        entry["slots"][site] = tuple(columns[index] for index in np.ndindex(2,2,n))
    require(len(specs)==2,"Expected two physical sources")
    return specs


def aliases(ref,records):
    """Retain explicit noncoding or ambiguous owners as vetoes on transcript fallback."""
    owners = defaultdict(set)
    for row in records:
        if row["status"]=="Approved":
            for key in ("ucsc_id","refseq_accession"):
                for entry in row[key].split("|"):
                    if match:=TRANSCRIPT.fullmatch(entry):
                        owners[match[1]].add(row["symbol"])
    indices = {g:i for i,g in enumerate(ref.genes)}
    def unique(names):
        return indices.get(next(iter(names))) if len(names)==1 else None
    return ({key:unique(names) for key,names in ref.names.items()},
            {key:unique(names) for key,names in owners.items()})


def nyu_match(keys,labels,ref,dictionary):
    """Resolve primary IDs and count all duplicate claims before accepting any locus."""
    names,transcripts = dictionary
    keys,labels = serum.vector(keys),serum.vector(labels)
    def identify(key):
        if tx:=TRANSCRIPT.fullmatch(key):
            return "transcript",transcripts.get(tx[1])
        mode,i = roster.identify(key,ref)
        if mode=="symbol" and i is None:
            return "alias",names.get(key)
        return mode,i

    candidates,claims,accessions = [],Counter(),Counter()
    for key,label in zip(keys,labels,strict=True):
        mode,i = identify(key)
        tx = TRANSCRIPT.fullmatch(key)
        if tx and tx[1] not in transcripts and label not in serum.MISSING:
            mode,i = "transcript_symbol",names.get(label)
        # A compound identifier or version variant may veto a duplicate, never assign it.
        hits = roster.collisions(key,ref)
        hits.update(identify(part)[1] for part in roster.SEPARATORS.split(key))
        hits.add(i)
        hits.discard(None)
        claims.update(hits)
        if tx:
            accessions[tx[1]] += 1
        candidates.append((i,mode,label,tx))
    selected,rejected,modes = {},Counter(),Counter()
    for row,(i,mode,label,tx) in enumerate(candidates):
        if i is None:
            rejected["unsupported_or_ambiguous"] += 1
        elif claims[i]!=1 or (tx and accessions[tx[1]]!=1):
            rejected["repeated_id"] += 1
        elif label not in serum.MISSING and label!=ref.genes[i] and names.get(label)!=i:
            rejected["name_conflict"] += 1
        elif ref.chromosome[i] not in roster.CHROMOSOMES:
            rejected["chromosome"] += 1
        else:
            selected[i] = row
            modes[mode] += 1
    return selected,dict(input=len(keys),mapped=len(selected),identifiers=dict(modes),rejected=dict(rejected))


def authenticate(body,spec):
    table = reader.decoded(body,spec,True)
    return dict(size=len(body),modified=spec["modified"],sha256=byte_digest(body),decoded_sha256=byte_digest(table))


def parse_table(table,spec,ref,dictionary):
    """Read each physical source once. All excluded measurements stay opaque."""
    ny = "NYU" in spec["slots"]
    keys,labels = [],[]
    counted = {site:[] for site in spec["slots"]}
    for fields in rows(table,spec["header"]):
        keys.append(fields[0].strip())
        labels.append(fields[-1] if ny else "")
        for site,cols in spec["slots"].items():
            counted[site].append([number(fields[k],True) for k in cols])
    for start in (0,1):
        require(len(keys)<=1 or not all(k==str(j) for j,k in enumerate(keys,start)),"Possible row counter")
    mapping,report = nyu_match(keys,labels,ref,dictionary) if ny else reader.match(keys,labels,ref)
    packets = {}
    for site,counts in counted.items():
        n = REPS[site]
        values = np.full((len(ref.genes),2,2,n),np.nan)
        values[list(mapping)] = np.asarray(counts)[list(mapping.values())].reshape(-1,2,2,n)
        diagnostic = dict(complete=len(mapping),absent=len(ref.genes)-len(mapping),assignment=report)
        packets[site] = dict(genes=np.asarray(ref.genes),values=values,diagnostics=diagnostic)
    return packets


def common_axis(packets,ref):
    require(set(packets)==set(SITES),"All three cohorts required")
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
    require(set(pins)=={"811","812","813"},"Incomplete freeze")
    for study,tag in (("811","drug"),("812","predictions"),("813","assessment")):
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
    return write(folder/"issued.json",dict(study=811,plan=PLAN,design=DESIGN,code=stamp(),synthetic=synthetic,
                 lock=pins["811"],locks={k:pins[k] for k in ("812","813")},files=files))


def preserve(root,bodies,pins,*,synthetic):
    require(synthetic==(root.resolve()!=ROOT) and not (root/"issued").exists(),"Wrong destination")
    specs = specification() if synthetic else preflight(pins)
    require(set(bodies)==set(specs),"Unexpected physical sources")
    sources = {url:authenticate(bodies[url],spec) for url,spec in specs.items()}
    private = root/"private"
    private.mkdir(mode=0o700)
    write(private/"sources.json",dict(locks=pins,sources=sources,synthetic=synthetic))
    saved = {}
    for url,body in bodies.items():
        path = private/url.split("/")[-1]
        with path.open("xb") as stream:
            stream.write(body)
        saved[url] = path.read_bytes()
        require(authenticate(saved[url],specs[url])==sources[url],"Raw member changed")
    ref = roster.reference()
    with serum.HGNC.open(encoding="utf-8") as stream:
        dictionary = aliases(ref,csv.DictReader(stream,delimiter="\t"))
    packets = {}
    for url,spec in specs.items():
        table = reader.decoded(saved[url],spec,True)
        packets.update(parse_table(table,spec,ref,dictionary))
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
        request = Request(url,headers={"Accept-Encoding":"identity","User-Agent":"VirtualCell-study811/1"})
        time.sleep(.65)
        with opener.open(request,timeout=180) as response:
            bodies[url] = transfer(response,url,meta)
    return preserve(ROOT,bodies,pins,synthetic=False)
