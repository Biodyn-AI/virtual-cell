"""Recover the HDF5 chunk index directly from Figshare on a RAM- and disk-constrained machine."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import h5py
from repeat_dry_mass_utah_remote import native_address_shift


class MetadataReader(io.RawIOBase):
    """Keep HDF5 index pages locally and fetch uncommon metadata pages from the publisher."""

    block = 4096

    def __init__(self, source):
        self.url = source["download_url"]
        self.size = source["size"]
        self.pos = 0
        self.pages = {}
        # MATLAB v7.3 uses v1 TREE nodes for chunk indexes. Cache nearby pages
        # opportunistically. A requested uncached page is always fetched from
        # its authentic physical file position, regardless of its contents.
        h = hashlib.md5()
        previous = b""
        carry = 0
        with urlopen(self.url, timeout=100) as stream:
            n = 0
            while page := stream.read(self.block):
                h.update(page)
                index = n // self.block
                if b"TREE" in previous[-3:] + page:
                    if previous:
                        self.pages[index - 1] = previous
                    carry = 5
                if index < 64 or n > self.size - 256 * 1024 or carry:
                    self.pages[index] = page
                carry = max(0, carry - 1)
                n += len(page)
                previous = page
        if n != self.size or h.hexdigest() != source["computed_md5"]:
            raise ValueError(f"Original Figshare bytes differ for {source['name']}")

    def seek(self, offset, whence=0):
        self.pos = (
            0 if whence == 0 else self.pos if whence == 1 else self.size
        ) + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buffer):
        end = min(self.size, self.pos + len(buffer))
        original = self.pos
        while self.pos < end:
            index, within = divmod(self.pos, self.block)
            if index not in self.pages:
                begin = index * self.block
                stop = min(self.size, begin + self.block)
                request = Request(
                    self.url, headers={"Range": f"bytes={begin}-{stop - 1}"}
                )
                with urlopen(request, timeout=40) as response:
                    if response.status != 206 or not response.headers[
                        "Content-Range"
                    ].startswith(f"bytes {begin}-{stop - 1}/"):
                        raise ValueError("Unverified original metadata range")
                    self.pages[index] = response.read()
                    if len(self.pages[index]) != stop - begin:
                        raise ValueError("Short original metadata page")
            n = min(end - self.pos, self.block - within)
            buffer[self.pos - original : self.pos - original + n] = self.pages[index][
                within : within + n
            ]
            self.pos += n
        return end - original


def layout_from_publisher(source, output):
    reader = MetadataReader(source)
    with h5py.File(reader) as handle:
        table = handle["tracks"]
        if (
            table.compression != "gzip"
            or table.shuffle
            or table.dtype.str != "<f8"
            or table.chunks[0] != 12
        ):
            raise ValueError("Unrecognized original MATLAB dataset layout")
        width = table.chunks[1]
        shift = native_address_shift(table, reader, handle.userblock_size)
        addresses = []
        for i in range(0, table.shape[1], width):
            info = table.id.get_chunk_info_by_coord((0, i))
            if info.filter_mask != 0:
                raise ValueError("Original chunk has a disabled filter")
            addresses.append([shift + info.byte_offset, info.size])
        if addresses != sorted(addresses):
            raise ValueError("Original native storage is unordered")
        layout = {
            "file": source["name"],
            "rows": table.shape[1],
            "width": width,
            "offsets": addresses,
        }
    with gzip.open(output, "wt") as stream:
        json.dump(layout, stream, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figshare", type=Path)
    parser.add_argument("filename")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = next(
        f
        for f in json.loads(args.figshare.read_text())["files"]
        if f["name"] == args.filename
    )
    layout_from_publisher(source, args.output)
