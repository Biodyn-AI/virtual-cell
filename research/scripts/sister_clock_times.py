"""Verify late Clemson frame times and well identities with the original microscope tags."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from lfct_acquisition_clocks import RemoteZip, acquisition
from lineage_clock import load, save
from sister_clock_transfer import FIELDS


def verify(xml, initial, frame):
    tags={e.tag:e.text for e in ElementTree.fromstring(xml).iter() if not len(e)}
    if not all(tags[k]==v for k,v in initial["tags"].items()):
        raise ValueError("Image field or acquisition geometry changed")
    time=datetime.strptime(tags["Date"]+" "+tags["Time"],"%m/%d/%y %H:%M:%S")
    seconds=(time-datetime.fromisoformat(initial["clock"])).total_seconds()
    return {"clock":time.isoformat(),"elapsed_seconds":seconds,"seconds_from_nominal":seconds-frame*900}


def run(early_folder,raw_folder,fetch):
    raw_folder.mkdir(exist_ok=True,parents=True)
    def field_record(field):
        p=early_folder/f"{field}-tiff-metadata.json.gz"
        first=load(p)
        num=min(map(int,first["images"]))
        initial=first["images"][str(num)]
        path=raw_folder/f"{field}-late-clocks.json.gz"
        if fetch and not path.exists():
            stream=RemoteZip(first["url"])
            with ZipFile(stream) as archive:
                members={int(m[1]):item for item in archive.infolist() if not item.filename.startswith("__MACOSX/")
                         and (m:=re.search(r"_(\d+)\.tif$",item.filename,re.I))}
                if sorted(members)!=list(range(num,num+385)) or members[num].filename!=initial["file"]:
                    raise ValueError("Microscope frames differ from the original series")
                records={}
                for frame in (288,384):
                    member=members[num+frame]
                    xml,signature=acquisition(stream,member)
                    verify(xml,initial,frame)
                    records[str(frame)]={"member":member.filename,"sha256":signature,"xml":xml}
            save(path,records)
        records=load(path)
        if first["field"] != field or first["n_frames"] != 385 or set(records) != {"288", "384"}:
            raise ValueError("Expected both late frames from the registered 385-frame field")
        for frame, row in records.items():
            match = re.search(r"_(\d+)\.tif$", row["member"], re.I)
            if not match or int(match[1]) != num+int(frame):
                raise ValueError("Archived TIFF member does not match its frame")
        return field,{"early_receipt_sha256":sha256(p.read_bytes()).hexdigest(),"late_receipt_sha256":sha256(path.read_bytes()).hexdigest(),
                      "source":first["url"],"well":initial["tags"]["Well"],
                      "frames":{frame:verify(row["xml"],initial,int(frame)) for frame,row in records.items()}}
    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(field_record,FIELDS))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("early","receipts","output"):
        p.add_argument(n,type=Path)
    p.add_argument("--fetch",action="store_true")
    a=p.parse_args()
    save(a.output,run(a.early,a.receipts,a.fetch))
