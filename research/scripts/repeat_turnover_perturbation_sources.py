"""Audit sample annotations and peptide table headers without decoding held values."""

import argparse
import csv
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import requests
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


class ZipDirectory(io.RawIOBase):
    """Expose just enough seekable HTTP range access for a ZIP directory and header."""

    def __init__(self, urls):
        self.urls = list(urls)
        self.position = 0
        self.cache = {}
        self.size = None
        self._block(0, 0)

    def _block(self, a, b):
        last = None
        for attempt in range(10):
            url = self.urls[attempt % len(self.urls)]
            try:
                with requests.get(
                    url,
                    params={"a": a, "b": b, "try": attempt // len(self.urls)},
                    headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(6, 22),
                ) as reply:
                    reply.raise_for_status()
                    declared = reply.headers.get("Content-Range", "")
                    if reply.status_code != 206 or not declared.startswith(
                        f"bytes {a}-{b}/"
                    ):
                        raise ValueError("Source did not serve requested ZIP bytes")
                    total = int(declared.split("/")[-1])
                    if self.size is not None and self.size != total:
                        raise ValueError("Mirror archive size differs")
                    data = reply.content
                    if len(data) != b - a + 1:
                        raise OSError("Unfinished ZIP byte range")
                    self.size = total
                    return data
            except (requests.RequestException, OSError, ValueError) as exc:
                last = exc
        raise OSError(f"Could not recover archive bytes {a}-{b}") from last

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise OSError("Negative ZIP offset")
        return self.position

    def read(self, count=-1):
        a = self.position
        b = self.size - 1 if count < 0 else min(self.size - 1, a + count - 1)
        if b < a:
            return b""
        if b - a > 4_000_000:
            raise ValueError("Requested range exceeds metadata budget")
        # Cache aligned small blocks. The ZIP reader makes many adjacent tiny
        # requests around the central directory and member local headers.
        chunk_size = 16384
        parts = []
        first, final = a // chunk_size, b // chunk_size
        for k in range(first, final + 1):
            start = k * chunk_size
            end = min(start + chunk_size, self.size) - 1
            if k not in self.cache:
                self.cache[k] = self._block(start, end)
            parts.append(self.cache[k][max(a - start, 0) : min(b, end) - start + 1])
        body = b"".join(parts)
        self.position = b + 1
        return body


def eligible_swiss(labels):
    qualifying = {}
    for subtype in ("Naive", "Mem"):
        for donor in sorted({s["donor"] for s in labels}):
            cols = [
                x
                for x in labels
                if x["subtype"] == subtype
                and x["donor"] == donor
                and x["time"] in ("6", "24")
                and x["state"] in ("Act", "Rest")
                and x["outlier"] == "0"
                and x["treatment"] == "NO"
            ]
            expected = {(state, t) for state in ("Act", "Rest") for t in ("6", "24")}
            if len(cols) == 4 and {(x["state"], x["time"]) for x in cols} == expected:
                qualifying[subtype + "/" + donor] = {
                    x["state"] + "/" + x["time"]: x["LFQ.names.H"].removeprefix(
                        "LFQ.intensity.H."
                    )
                    for x in cols
                }
    return qualifying


def metadata(root, output, site):
    source = root / "2026-12-07-repeat-turnover-external/source"
    original = json.loads((source / (site + "_selected_entry.json")).read_text())
    # Both HTTPS names are published EMBL-EBI mirrors of the same accession.
    # Require the known parent member metadata to identify the exact archive.
    primary = original["url"]
    mirror = primary.replace(
        "ftp.pride.ebi.ac.uk/pride/data/archive/", "ftp.ebi.ac.uk/pride-archive/"
    )
    raw = ZipDirectory((mirror, primary))
    url = primary
    with zipfile.ZipFile(raw) as z:
        parent = z.getinfo(original["entry"])
        if (parent.CRC, parent.file_size, parent.compress_size) != (
            original["crc32"],
            original["file_size"],
            original["compressed_size"],
        ):
            raise ValueError(
                "Source archive differs from the original proteinGroups deposition"
            )
        matches = [
            i
            for i in z.infolist()
            if Path(i.filename).name in ("peptides.txt", "evidence.txt")
        ]
    rows = {}
    for info in matches:
        raw.seek(info.header_offset)
        hdr = raw.read(30)
        if hdr[:4] != b"PK\x03\x04":
            raise ValueError("ZIP member header missing")
        a, b = struct.unpack_from("<HH", hdr, 26)
        start = info.header_offset + 30 + a + b
        row = {
            "member": info.filename,
            "method": info.compress_type,
            "offset": start,
            "bytes": info.file_size,
            "compressed_bytes": info.compress_size,
            "crc32": info.CRC,
        }
        if Path(info.filename).name == "peptides.txt":
            raw.seek(start)
            chunk = raw.read(min(65536, info.compress_size))
            if info.compress_type == 8:
                first = zlib.decompressobj(-15).decompress(chunk)
            elif info.compress_type == 9:
                import inflate64

                first = inflate64.Inflater().inflate(chunk)
            else:
                raise ValueError("Unrecognized ZIP compression method")
            header, sep, _ = first.partition(b"\n")
            if not sep:
                raise ValueError("Could not read the complete peptide table header")
            cols = header.decode("utf-8-sig").strip().split("\t")
            row["header"] = cols
        rows[Path(info.filename).name] = row
    output.mkdir(exist_ok=True, parents=True)
    save_json(
        output / (site + "_peptide_archive.json"),
        {"url": url, "archive_bytes": raw.size, "members": rows},
    )
    if site == "swiss":
        with (source / "SILAC_ALL_annotation.csv").open() as stream:
            labels = list(csv.DictReader(stream))
        qualifying = eligible_swiss(labels)
        save_json(
            output / "swiss_donor_metadata.json",
            {
                "source_sha256": digest(source / "SILAC_ALL_annotation.csv"),
                "qualifying": qualifying,
            },
        )
    print(
        site,
        {k: (v["bytes"], len(v.get("header", []))) for k, v in rows.items()},
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analyses", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("site", choices=("swiss", "dundee"))
    a = cli.parse_args()
    metadata(a.analyses, a.output, a.site)
