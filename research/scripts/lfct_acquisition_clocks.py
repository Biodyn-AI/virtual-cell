"""Read acquisition time and plate location from the BioTek metadata of LFCT images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import zlib

SITE = "https://davislab.github.io/LFCT-dataset/mcf10a.html"


class RemoteZip(io.RawIOBase):
    """Allow ZipFile to read the directory using exact HTTP ranges."""
    def __init__(self, link):
        self.pos = 0
        with urlopen(Request(link, headers={"Range": "bytes=0-0"}), timeout=45) as response:
            self.url = response.url
            self.size = int(response.headers["Content-Range"].split("/")[-1])

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = max(0, offset + (self.size if whence == 2 else self.pos if whence == 1 else 0))
        return self.pos

    def read(self, count=-1):
        count = self.size-self.pos if count < 0 else min(count,self.size-self.pos)
        if count <= 0:
            return b""
        with urlopen(Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos+count-1}"}), timeout=60) as response:
            if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {self.pos}-"):
                raise ValueError("The source did not serve the requested range")
            chunk = response.read(count)
        if len(chunk) != count:
            raise ValueError("Truncated source bytes")
        self.pos += count
        return chunk


def clock_indices(times):
    ordered = sorted(times)
    if not ordered or ordered[0] not in (0, 1) or ordered != list(range(ordered[0], ordered[0]+len(times))):
        raise ValueError("Source frame numbering has gaps")
    initial = times[ordered[0]]
    picked = [ordered[0]]
    for h in (24, 48):
        target = initial + timedelta(hours=h)
        nearest = min(ordered, key=lambda n: abs(times[n]-target))
        if abs((times[nearest]-target).total_seconds()) > 240:
            raise ValueError(f"No measured frame near {h} hours")
        picked.append(nearest)
    return picked


def acquisition(source, member):
    source.seek(member.header_offset)
    header = source.read(30)
    name, extra = struct.unpack_from("<HH", header, 26)
    source.seek(member.header_offset+30+name+extra)
    payload = source.read(member.compress_size)
    if member.compress_type == 8:
        payload = zlib.decompress(payload, -15)
    elif member.compress_type != 0:
        raise ValueError("Unsupported TIFF compression in the source ZIP")
    if len(payload) != member.file_size or zlib.crc32(payload) != member.CRC:
        raise ValueError("TIFF size or ZIP CRC mismatch")
    endian = "<" if payload[:2] == b"II" else ">"
    offset, = struct.unpack_from(endian+"I", payload, 4)
    tags, = struct.unpack_from(endian+"H", payload, offset)
    for i in range(tags):
        tag, typ, size, start = struct.unpack_from(endian+"HHII", payload, offset+2+i*12)
        if tag == 270 and typ == 2:
            text = payload[start:start+size].rstrip(b"\0").decode()
            return text, hashlib.sha256(payload).hexdigest()
    raise ValueError("BioTek ImageDescription is missing")


def metadata_for_field(field, link, annotation_start=0):
    stream = RemoteZip(link)
    with ZipFile(stream) as archive:
        members = {int(m[1]): v for v in archive.infolist() if not v.filename.startswith("__MACOSX/")
                   and (m := re.search(r"_(\d+)\.tif$", v.filename, re.I))}
        times = {n: datetime(*v.date_time) for n, v in members.items()}
        evidence = {}
        first = min(times)
        relative = {n-annotation_start: t for n, t in times.items() if n >= first + annotation_start}
        try:
            chosen = [n+annotation_start for n in clock_indices(relative)]
        except ValueError:
            # Some exported files have an archive-write date. The frame counts
            # and the two registered cadences identify candidates, which must
            # then be validated against the microscope clocks themselves.
            step = {433: 144, 385: 96}[len(members)]
            chosen = [min(members)+annotation_start+j*step for j in range(3)]
        for n in chosen:
            raw, sha = acquisition(stream, members[n])
            if not raw.lstrip().startswith("<"):
                raise ValueError("Exported TIFF has no BioTek clock or well metadata")
            root = ET.fromstring(raw)
            tags = {e.tag: e.text for e in root.iter() if len(e)==0}
            clock = datetime.strptime(tags["Date"]+" "+tags["Time"], "%m/%d/%y %H:%M:%S")
            evidence[n] = {"file": members[n].filename, "archive_time": times[n].isoformat(), "sha256": sha, "xml": raw, "clock": clock.isoformat(),
                           "tags": {k: tags[k] for k in ("Plate","Well","ObjectiveSize","ImageWidthMicrons","ImageHeightMicrons",
                               "HorizontalOffsetMicrons","VerticalOffsetMicrons")}}
    return {"field": field, "url": link, "n_frames": len(members), "images": evidence, **({"annotation_start": annotation_start} if annotation_start else {})}


def clock_summary(record):
    images = sorted((int(k), v) for k, v in record["images"].items())
    origin = datetime.fromisoformat(images[0][1]["clock"])
    base = images[0][1]["tags"]
    if not all(im["tags"] == base for _, im in images):
        raise ValueError(f"Image field or lens changed for {record['field']}")
    tags = {"plate": base["Plate"], "well": base["Well"], "magnification": int(base["ObjectiveSize"]),
            "width_um": float(base["ImageWidthMicrons"]), "height_um": float(base["ImageHeightMicrons"]),
            "x_um": float(base["HorizontalOffsetMicrons"]), "y_um": float(base["VerticalOffsetMicrons"])}
    clocks = [{"xml_index": n-images[0][0]+record.get("annotation_start",0), "microscope_time": im["clock"], "hours": (datetime.fromisoformat(im["clock"])-origin).total_seconds()/3600.}
              for n, im in images]
    if any(abs(row["hours"] - nominal)*60 > 4 for row, nominal in zip(clocks, (0, 24, 48))):
        raise ValueError("Microscope timestamps do not cover the requested 24 and 48 h landmarks")
    return dict(tags, start_date=origin.date().isoformat(), n_frames=record["n_frames"], clocks=clocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--a1-shifted", action="store_true", help="Read the first-observed-frame evaluation window in A1")
    args = parser.parse_args()
    args.receipts.mkdir(parents=True, exist_ok=True)
    html = urlopen(SITE,timeout=30).read().decode()
    links = re.findall(r'<h[234][^>]*>\s*(FLD_\d+)\s*</h[234]>[\s\S]*?<p>\s*<a href="[^"]+"[^>]*>pc</a>\s*\|\s*<a href="https://clemson.box.com/s/([\w]+)"[^>]*>rfp</a>', html)
    # The subsequent webpage sections repeat field names for sparse display
    # movies. Use just the first RFP image collection for each of the 18 fields.
    index = {}
    for field, key in links:
        index.setdefault(field, "https://clemson.box.com/shared/static/"+key+".zip")
    if len(index) != 18:
        raise ValueError(f"Expected the 18 MCF10A image collections, got {len(index)}")

    if args.a1_shifted:
        index = {"FLD_102": index["FLD_102"]}

    def inspect(item):
        field, link = item
        suffix = "-shifted" if args.a1_shifted else ""
        path = args.receipts/f"{field}{suffix}-tiff-metadata.json.gz"
        if not path.exists():
            for attempt in range(3):
                try:
                    raw = metadata_for_field(field, link, int(args.a1_shifted))
                    break
                except OSError:
                    if attempt == 2:
                        raise
            path.write_bytes(gzip.compress(json.dumps(raw,sort_keys=True).encode(),mtime=0))
        record = json.loads(gzip.decompress(path.read_bytes()))
        summary=clock_summary(record)
        print(field,summary["well"], [v["xml_index"] for v in summary["clocks"]],flush=True)
        return field, dict(summary, source=link, receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    def try_field(item):
        try:
            return inspect(item)
        except Exception as exc:
            print(item[0], type(exc).__name__, str(exc), flush=True)
            return item[0], {"error": str(exc), "source": item[1]}
    with ThreadPoolExecutor(5) as pool:
        fields = dict(pool.map(try_field,reversed(list(index.items()))))
    args.output.write_bytes(gzip.compress(json.dumps(fields,sort_keys=True,separators=(",",":")).encode(),mtime=0))
