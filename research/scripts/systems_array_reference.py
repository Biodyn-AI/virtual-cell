"""Study 864. A public, normal-tissue GPL570 baseline, independent of target assays."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.request import build_opener, HTTPRedirectHandler, Request

import numpy as np
from scripts import systems_egf_eligibility as array


BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell")
HOME = BASE / "analyses/2026-12-19-systems-array-reference"
ANNOTATION = BASE / "backups/2026-11-19T142151Z-rna-kinetics/assay-sources/early-rna-challenges/GPL570.annot.gz"
GPL = "d7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394"
PLAN = "c1ac920f103a27bc928e5a41d4011b7850a2caf1ecd6580cb6033c44a385ef32"
META = "9c26f4e4da23c77158f33c0fad5f52551c43b629d964d9436766c4db9984f9da"
NAME = "GSE3526_series_matrix.txt.gz"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE3nnn/GSE3526/matrix/" + NAME
MODIFIED = "Sun, 04 Oct 2026 00:30:01 GMT"
SIZE = 85860948
CODE = ("scripts/systems_array_reference.py","scripts/systems_array_reference_verify.py",
        "tests/test_systems_array_reference.py","scripts/systems_egf_eligibility.py",
        "scripts/systems_oxygen_roster.py","scripts/systems_serum_roster.py")
require, one = array.require, array.one


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024**2):
            checksum.update(block)
    return checksum.hexdigest()


def stamp():
    return {name:digest(Path(name)) for name in CODE}


def sample(fields):
    for key,expected in dict(type="RNA", molecule_ch1="total RNA", platform_id="GPL570", series_id="GSE3526",
                             organism_ch1="Homo sapiens", taxid_ch1="9606", channel_count="1",
                             characteristics_ch1="Normal tissue", data_processing="RMA", data_row_count="54613").items():
        require(one(fields,key)==expected, "Wrong "+key)
    require(one(fields,"status").startswith("Public on ") and "treatment_protocol_ch1" not in fields
            and "growth_protocol_ch1" not in fields, "Not a normal-tissue profile")
    title = one(fields,"title")
    tissue,_,person = title.rpartition("_")
    source = one(fields,"source_name_ch1")
    require(title==one(fields,"description") and tissue and re.fullmatch(r"[1-9]|10",person)
            and (source==tissue or person=="10" and source==tissue+"0"), "Unclear tissue label")
    return title,tissue.replace("_"," ")


def metadata():
    manifest = HOME / "registration/metadata.sha256"
    require(digest(manifest)==META and digest(Path("docs/repeat_systems_array_reference_plan.md"))==PLAN,
            "Registration changed")
    folder = HOME/"metadata"
    for line in manifest.read_text().splitlines():
        pin,name = line.split()
        require(digest(folder/name)==pin,"Metadata changed")
    study = array.records((folder/"GSE3526.self.txt").read_text(),"Series")["GSE3526"]
    records = array.records((folder/"GSE3526.gsm.txt").read_text(),"Sample")
    require(one(study,"platform_id")=="GPL570" and one(study,"pubmed_id")=="16572319"
            and one(study,"platform_organism")=="Homo sapiens" and len(records)==353
            and sorted(records)==sorted(study["sample_id"]), "Series or channel change")
    samples = {gsm:sample(f) for gsm,f in records.items()}
    tissues = Counter(t for _,t in samples.values())
    require(len(tissues)==65 and tissues["mammary gland"]==3 and len(set(samples.values()))==353, "Roster")
    return samples


def platform():
    ref = array.roster.reference()
    require(digest(ANNOTATION)==GPL,"Platform changed")
    with gzip.open(ANNOTATION,"rt") as stream:
        mapping, reasons = array.probe_map("GPL570",stream,ref)
    with gzip.open(ANNOTATION,"rt") as stream:
        for line in stream:
            if line.strip()=="!platform_table_begin":
                break
        next(stream)
        keys=set()
        for line in stream:
            if line.strip()=="!platform_table_end":
                break
            keys.add(line.partition("\t")[0])
    require(len(keys)==54675 and len(mapping)==34909 and len(set(mapping.values()))==16668,"Annotation roster")
    return ref,keys,mapping,reasons


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise ValueError("Unexpected redirect")


def check_headers(response):
    h=response.headers
    require(response.url==URL and response.status==200 and h.get_all("Content-Length")==[str(SIZE)]
            and h.get_all("Content-Encoding",["identity"])==["identity"] and h.get_all("Last-Modified")==[MODIFIED]
            and not h.get_all("Content-Range") and not h.get_all("Location"), "Transport identity")


def fetch():
    folder = HOME/"source"
    require(not (folder/NAME).exists(),"Already downloaded")
    request=Request(URL,headers={"Accept-Encoding":"identity"})
    with build_opener(NoRedirect()).open(request,timeout=150) as response:
        check_headers(response)
        pin=sha256()
        size=0
        with (folder/NAME).open("xb") as stream:
            while block:=response.read(1024**2):
                size+=len(block)
                require(size<=SIZE,"Unexpected size")
                pin.update(block)
                stream.write(block)
        require(size==SIZE and pin.hexdigest()==digest(folder/NAME),"Incomplete transfer")
    with (folder/"source.json").open("x") as stream:
        print(json.dumps(dict(url=URL,size=size,modified=MODIFIED,sha256=pin.hexdigest()),indent=2),file=stream)
    print("Source",pin.hexdigest())


def table(stream,samples,keys,mapping,expected_rows):
    meta={}
    for line in stream:
        if line.strip()==b"!series_matrix_table_begin":
            break
        key = line.partition(b"\t")[0]
        if key in (b"!Series_geo_accession",b"!Sample_title",b"!Sample_geo_accession",b"!Sample_platform_id"):
            require(key not in meta,"Duplicate metadata")
            meta[key]=next(csv.reader([line.decode()],delimiter="\t"))[1:]
    labels=meta.get(b"!Sample_geo_accession",[])
    require(meta.get(b"!Series_geo_accession")==["GSE3526"] and sorted(labels)==sorted(samples)
            and meta.get(b"!Sample_title")==[samples[gsm][0] for gsm in labels]
            and meta.get(b"!Sample_platform_id")==["GPL570"]*len(labels),"Sample identity")
    header=next(csv.reader([stream.readline().decode()],delimiter="\t"))
    require(header==["ID_REF",*labels],"Matrix header")
    ids=sorted(mapping)
    index={key:i for i,key in enumerate(ids)}
    values=np.full((len(ids),len(labels)),np.nan)
    seen=set()
    for line in stream:
        if line.strip()==b"!series_matrix_table_end":
            break
        token,_,raw=line.rstrip(b"\r\n").partition(b"\t")
        key=(token[1:-1] if token.startswith(b'"') and token.endswith(b'"') else token).decode("ascii")
        require(key in keys and key not in seen and line.count(b"\t")==len(labels),"Platform ID or row width")
        seen.add(key)
        if key in mapping:
            require(not re.search(rb"[^0-9eE.+\-\t]",raw),"Malformed numeric field")
            values[index[key]]=raw.split(b"\t")
    else:
        raise ValueError("Missing terminator")
    require(len(seen)==expected_rows and not stream.read().strip(b"\r\n") and np.isfinite(values).all(),
            "Invalid source grid")
    return dict(probe_id=np.array(ids),atlas_index=np.array([mapping[k] for k in ids],dtype=np.int64),
                rma=values,samples=np.array(labels),sample_tissue=np.array([samples[k][1] for k in labels]))


def summarize(packet,genes,chromosome):
    probes,owners,values=packet["probe_id"],packet["atlas_index"],packet["rma"]
    tissue=packet["sample_tissue"]
    require(values.shape==(len(owners),len(tissue)) and np.isfinite(values).all() and
            len(probes)==len(set(probes))==len(owners) and (owners>=0).all() and (owners<len(genes)).all(),
            "Invalid probe packet")
    n=len(genes)
    standard=np.array([bool(array.AFFY_STANDARD.fullmatch(key)) for key in probes])
    counts=np.bincount(owners,minlength=n)
    supported=np.flatnonzero(counts)
    ordered=np.argsort(owners)
    start=np.cumsum(counts)-counts
    medians=np.empty((len(supported),len(tissue)))
    deviations=np.empty_like(medians)
    for i,gene in enumerate(supported):
        block=values[ordered[start[gene]:start[gene]+counts[gene]]]
        medians[i]=np.median(block,axis=0)
        deviations[i]=np.median(np.abs(block-medians[i]),axis=0)
    names,sizes=np.unique(tissue,return_counts=True)
    rma,spread,variability = (np.full((n,len(names)),np.nan) for _ in range(3))
    for j,key in enumerate(names):
        subset=tissue==key
        block=medians[:,subset]
        rma[supported,j]=np.median(block,axis=1)
        spread[supported,j]=np.median(deviations[:,subset],axis=1)
        variability[supported,j]=np.median(np.abs(block-rma[supported,j,None]),axis=1)
    return dict(genes=np.asarray(genes), chromosome=np.asarray(chromosome), tissues=names, n_samples=sizes,
                rma=rma, spread=spread, variability=variability, probe_count=counts,
                standard_count=np.bincount(owners[standard],minlength=n))


def percentiles(rma,train):
    """Compute tissue-specific midranks using only supported training genes for the reference."""
    rma,train=np.asarray(rma),np.asarray(train)
    require(rma.ndim==2 and not np.isinf(rma).any() and train.ndim==1,"Invalid rank input")
    if train.dtype==bool:
        require(train.shape==(len(rma),),"Wrong training mask")
        train=np.flatnonzero(train)
    require(train.dtype.kind in "iu" and len(train) and train[0]>=0 and train[-1]<len(rma)
            and np.all(train[1:]>train[:-1]),"Training indices")
    out=np.full(rma.shape,np.nan)
    for j,x in enumerate(rma.T):
        reference=np.sort(x[train][np.isfinite(x[train])])
        require(len(reference),"No available reference genes")
        ok=np.isfinite(x)
        out[ok,j]=(np.searchsorted(reference,x[ok])+np.searchsorted(reference,x[ok],side="right"))/(2*len(reference))
    return out


def issue(pin,lock):
    samples=metadata()
    ref,keys,mapping,reasons=platform()
    source=HOME/"source"/NAME
    note=json.loads((HOME/"source/source.json").read_text())
    require(source.stat().st_size==SIZE and digest(source)==pin and
            note==dict(url=URL,size=SIZE,modified=MODIFIED,sha256=pin),"Source pin")
    with gzip.open(source,"rb") as stream:
        packet=table(stream,samples,keys,mapping,54613)
    profiles=summarize(packet,ref.genes,ref.chromosome)
    out=HOME/"issued"
    out.mkdir()
    files={}
    for name,payload in [("profiles.npz",profiles),("probes.npz",packet)]:
        with (out/name).open("xb") as stream:
            np.savez_compressed(stream,**payload)
        files[name]=digest(out/name)
    receipt=dict(study=864,plan=PLAN,code=stamp(),lock=lock,metadata=META,platform=GPL,
                 static={p.name:v for p,v in array.roster.serum.PINS.items()},source=note,files=files,
                 probes=reasons,tissues=profiles["tissues"].tolist(),samples=profiles["n_samples"].tolist(),
                 genes=int((profiles["probe_count"]>0).sum()), standard_genes=int((profiles["standard_count"]>0).sum()))
    with (out/"issued.json").open("x") as stream:
        print(json.dumps(receipt,indent=2),file=stream)
    print("Issued",digest(out/"issued.json"))


def run(action,lock,*pins):
    manifest=HOME/"frozen.sha256"
    require(digest(manifest)==lock, "Frozen program")
    for line in manifest.read_text().splitlines():
        expected,name=line.split("  ",1)
        require(digest(HOME/name)==expected,"Program member")
    require(stamp()==json.loads((HOME/"program.json").read_text())["code"],"Changed source")
    if action=="fetch" and not pins:
        metadata()
        platform()
        fetch()
    elif action=="issue" and len(pins)==1:
        issue(pins[0],lock)
    else:
        raise ValueError("Expected fetch or issue")


if __name__=="__main__":
    run(*sys.argv[1:])
