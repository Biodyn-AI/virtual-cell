"""Index the RNA assay and cell annotations in an uncompressed UCLA XDR RDS.

Use `gzip -dc original.rds > object.xdr` on a volume with scratch space.
rdata==1.1.0 handles R's object/reference grammar. Keep numeric payloads as
read-only file-backed arrays so the other assays never need to fit in RAM.
"""
import mmap
import struct

import numpy as np
from rdata.parser._parser import Parser, RObjectType, parse_r_object_info
from rdata.parser._xdr import ParserXDR


class MappedXDR(ParserXDR):
    def __init__(self, source):
        Parser.__init__(self, expand_altrep=False)
        self.file = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)

    def parse_int(self):
        return struct.unpack(">i", self.file.read(4))[0]

    def _parse_array(self, dtype):
        size = self.parse_int()
        if size == -1:  # R stores long-vector lengths in the following 64 bits.
            size = struct.unpack(">Q", self.file.read(8))[0]
        return self._parse_array_values(dtype, size)

    def _parse_array_values(self, dtype, length):
        dtype = np.dtype(dtype).newbyteorder(">")
        start = self.file.tell()
        if length < 0:
            raise ValueError("Negative XDR vector length")
        self.file.seek(start + dtype.itemsize * length)
        return np.frombuffer(self.file, dtype=dtype, count=length, offset=start)

    # The default rdata implementation masks missing integers by mutating the
    # entire array. Leave the R sentinel in place, including in factor columns.
    def parse_nullable_int_array(self, **kwargs):
        return self._parse_array(np.int32)

    def parse_nullable_bool_array(self, **kwargs):
        return self._parse_array(np.int32)


def symbol(node):
    if node.info.type == RObjectType.REF:
        node = node.referenced_object
    if node.info.type != RObjectType.SYM:
        raise ValueError("Expected an R symbol")
    return node.value.value.decode()


def attributes(node):
    attrs = {}
    pair = node.attributes
    while pair is not None and pair.info.type == RObjectType.LIST:
        value, rest = pair.value
        attrs[symbol(pair.tag)] = value
        pair = rest
    return attrs


def strings(node):
    if node.info.type != RObjectType.STR:
        raise ValueError("Expected character data")
    return [item.value.decode() if item.value is not None else None for item in node.value]


def annotations(node):
    if node.info.type == RObjectType.STR:
        return np.asarray(strings(node), dtype=object)
    levels = attributes(node).get("levels")
    if levels is None:
        return node.value
    labels = np.asarray([None, *strings(levels)], dtype=object)
    codes = node.value
    if np.any((codes != -2147483648) & ((codes < 1) | (codes >= len(labels)))):
        raise ValueError("Unknown R factor code")
    return labels[np.where(codes == -2147483648, 0, codes)]


def read_assay_and_cells(source):
    return read_slots(MappedXDR(source))


def read_slots(reader):
    if reader.file.read(2) != b"X\n":
        raise ValueError("Expected a decompressed XDR RDS")
    reader.parse_extra_info(reader.parse_versions())
    if parse_r_object_info(reader.parse_int()).type != RObjectType.S4:
        raise ValueError("Expected the deposited S4 Seurat object")
    refs, counts = [], None
    while True:
        slot = parse_r_object_info(reader.parse_int())
        if slot.type != RObjectType.LIST or not slot.tag or slot.attributes:
            raise ValueError("RNA assay and metadata must precede the end of the Seurat slots")
        name = symbol(reader.parse_R_object(refs))
        obj = reader.parse_R_object(refs)
        if name == "assays":
            names = strings(attributes(obj)["names"])
            counts = attributes(attributes(obj.value[names.index("RNA")])["counts"])
            if strings(counts["class"]) != ["dgCMatrix"]:
                raise ValueError("Expected original sparse UMI counts in RNA@counts")
        if name == "meta.data" and counts is not None:
            cols = strings(attributes(obj)["names"])
            return counts, strings(attributes(obj)["row.names"]), dict(zip(cols, obj.value))
