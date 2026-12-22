"""Restore a Hillis study acquisition and its submitted identifications from the signed-size manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.request import Request, urlopen

from search_myc_raw_fraction import checksum

MANIFEST=Path(__file__).resolve().parents[1]/"results/hillis_native_raw_source_manifest.json"


def verified_download(target,url,digest,size=None,open_url=urlopen):
    if target.exists():
        if (size is None or target.stat().st_size==size) and checksum(target)==digest:
            return
        raise ValueError(f"Existing file differs: {target}")
    # Unique staging names allow concurrent replays. All successful writers publish the same signed bytes.
    with tempfile.NamedTemporaryFile(dir=target.parent,prefix=target.name+".",delete=False) as staging:
        stage_path=Path(staging.name)
        h=hashlib.sha256()
        received=0
        try:
            with open_url(url) as response:
                for block in iter(lambda:response.read(1024**2),b""):
                    received+=len(block)
                    if size is not None and received>size:
                        raise ValueError("Downloaded size or digest differs")
                    staging.write(block)
                    h.update(block)
            if (size is not None and received!=size) or h.hexdigest()!=digest:
                raise ValueError("Downloaded size or digest differs")
            staging.flush()
            os.fsync(staging.fileno())
            if target.exists() and checksum(target)!=digest:
                raise ValueError(f"Existing file differs: {target}")
            stage_path.replace(target)
        finally:
            if stage_path.exists():
                stage_path.unlink()


def acquire(path,entry):
    size=entry["bytes"]
    last_failure=None
    for attempt in range(3):
        for address in (entry["url"],entry["ebi_url"]):
            try:
                verified_download(path,Request(address,headers={"Range":f"bytes=0-{size-1}"}),entry["sha256"],size,
                                  open_url=lambda req:urlopen(req,timeout=120))
                with path.open("rb") as f:
                    if hashlib.sha256(f.read(entry["prefix_bytes"])).hexdigest()!=entry["prefix_sha256"]:
                        raise ValueError("Changed vendor header")
                return
            except (OSError,ValueError) as exc:
                if path.exists():
                    raise
                last_failure=exc
        if attempt<2:
            time.sleep(2**attempt)
    raise RuntimeError(f"Could not restore {path.name}") from last_failure


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--plexes",nargs="+",choices=list("ABCD"),default=list("ABCD"))
    a=cli.parse_args()
    a.directory.mkdir(exist_ok=True,parents=True)
    for p in dict.fromkeys(a.plexes):
        row=json.loads(MANIFEST.read_bytes())["sources"][p]
        acquire(a.directory/f"{p}.raw",row)
        mzid=a.directory/row["deposited_mzid_url"].rsplit("/",1)[-1]
        verified_download(mzid,row["deposited_mzid_url"],row["deposited_mzid_sha256"])
        # Keep the historical second-provider receipt used by the whole-search reviewer.
        readback=a.directory/f"{p}.readback.json"
        recorded={k:row[k] for k in ("sha256","url","bytes")}
        if readback.exists() and json.loads(readback.read_bytes())!=recorded:
            raise ValueError(f"Existing independent receipt differs: {readback}")
        if not readback.exists():
            readback.write_text(json.dumps(recorded)+"\n")
        print(p,row["bytes"],row["sha256"],flush=True)
