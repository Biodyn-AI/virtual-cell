"""Decode the public WTC11 CM/NPC guide tables as inert records without importing source globals."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import re

import numpy as np


class Record:
    def __new__(cls, *args, **kwargs):
        item = object.__new__(cls)
        item.args = args
        item.kwargs = kwargs
        return item

    def __setstate__(self, state):
        self.state = state

    def __call__(self, *args, **kwargs):
        return BlockCall(self, *args, **kwargs)


class BlockCall(Record):
    pass


# All source global names map to inert local data records. Source code and
# NumPy/pandas constructors are never imported or invoked by the loader.
SYMBOLS = {
    name: type(name.split('.')[-1], (Record,), {})
    for name in (
        'pandas.core.frame.DataFrame',
        'pandas.core.internals.managers.BlockManager',
        'functools.partial',
        'pandas.core.internals.blocks.new_block',
        'numpy.core.multiarray._reconstruct',
        'numpy.ndarray',
        'numpy.dtype',
        'pandas.core.indexes.base._new_Index',
        'pandas.core.indexes.base.Index',
        'builtins.slice',
        'numpy.core.numeric._frombuffer',
        'pandas._libs.internals._unpickle_block',
        'pandas.core.indexes.range.RangeIndex',
    )
}


class PassiveFrame(pickle.Unpickler):
    def find_class(self, module, name):
        key = module + '.' + name
        if key not in SYMBOLS:
            raise ValueError('Unregistered source global ' + key)
        return SYMBOLS[key]

    def persistent_load(self, key):
        raise ValueError('Unexpected external object reference')


def single_assignments(cells, guides, blocks, filtered):
    if (
        len(cells) != len(set(cells))
        or len(guides) != len(set(guides))
        or len(filtered) != len(set(filtered))
    ):
        raise ValueError('Nonunique guide or cell axes')
    if not all(re.fullmatch('[ACGT]{16}-[0-9]+', b) for b in cells):
        raise ValueError('Unexpected cell barcode')
    if not all(re.fullmatch(r'(?:[A-Za-z0-9._-]+:sg[0-9]+|non-targeting_[0-9]+)', s) for s in guides):
        raise ValueError('Unrecognized guide name')
    if set(filtered) - set(cells):
        raise ValueError('Filtered barcode is absent from guide matrix')
    seen = np.zeros(len(cells), dtype=bool)
    calls = np.full(len(cells), -1)
    histogram = Counter()
    for ix, values in blocks:
        if (
            len(np.unique(ix)) != len(ix)
            or np.any(ix < 0)
            or np.any(ix >= len(cells))
            or np.any(seen[ix])
        ):
            raise ValueError('Overlapping or invalid guide block placement')
        if values.shape != (len(ix), len(guides)):
            raise ValueError('Unexpected guide block axes')
        seen[ix] = True
        for lo in range(0, len(ix), 1024):
            chunk = values[lo : lo + 1024]
            if np.isinf(chunk).any() or np.any(np.nan_to_num(chunk) < 0):
                raise ValueError('Invalid guide count')
            positive = chunk > 0
            counts = positive.sum(1)
            histogram.update(counts.tolist())
            single = counts == 1
            calls[ix[lo : lo + len(chunk)][single]] = positive[single].argmax(1)
    if not seen.all():
        raise ValueError('Missing original column placements')
    lookup = {b: i for i, b in enumerate(cells)}
    eligible = np.array([lookup[b] for b in filtered])
    selected = eligible[calls[eligible] >= 0]
    hits = np.asarray(guides)[calls[selected]]
    barcodes = np.asarray(cells)[selected]
    out = dict(
        barcodes=barcodes,
        targets=np.array(['NT' if s.startswith('non-targeting_') else s.split(':')[0] for s in hits]),
        suffixes=np.array([s.rsplit('-', 1)[-1] for s in barcodes]),
        guides=hits,
    )
    stats = dict(
        total_cells=len(cells),
        filtered=len(filtered),
        eligible=len(selected),
        guides=len(guides),
        multiple_guides=sum(n for k, n in histogram.items() if k > 1),
        raw_positive_guide_histogram={str(k): v for k, v in sorted(histogram.items())},
        filtered_target_counts=dict(Counter(out['targets'].tolist())),
    )
    return out, stats


def metadata_and_offsets(path):
    """Replace top-level protocol-4 binary arrays with references to their byte ranges."""
    import io
    import struct

    metadata = io.BytesIO()
    ranges = []
    with path.open('rb') as source:
        while opcode := source.read(1):
            if opcode == b'\x80':
                if source.read(1) != b'\x04':
                    raise ValueError('Unsupported source protocol')
                metadata.write(b'\x80\x04')
            elif opcode == b'\x95':
                length = source.read(8)
                n = struct.unpack('<Q', length)[0]
                if n > 2_000_000:
                    raise ValueError('Unexpectedly large metadata frame')
                frame = source.read(n)
                if len(frame) != n:
                    raise ValueError('Truncated dataframe frame')
                metadata.write(opcode + length + frame)
            elif opcode == b'B':
                n = struct.unpack('<I', source.read(4))[0]
                index = len(ranges)
                ranges.append((source.tell(), n))
                source.seek(n, 1)
                metadata.write(b'B' + struct.pack('<I', 4) + struct.pack('<I', index))
            else:
                raise ValueError('Unexpected top-level opcode in pinned pandas source')
    metadata.seek(0)
    return PassiveFrame(metadata).load(), ranges


def decoded_blocks(path):
    import struct

    table, ranges = metadata_and_offsets(path)
    manager = table.state['_mgr']
    if type(table).__name__ != 'DataFrame' or type(manager).__name__ != 'BlockManager':
        raise ValueError('Expected the two-dimensional author pandas table')
    records, axes = manager.args

    def axis(axis_record):
        state = axis_record.args[1]['data'].state
        if (
            state[1] != (len(state[4]),)
            or state[2].args[0] != 'O8'
            or not all(isinstance(s, str) for s in state[4])
        ):
            raise ValueError('Expected the annotated string axis')
        return state[4]

    cells, guides = map(axis, axes)

    def numeric(record):
        _, shape, dtype, fortran, token = record.state
        if dtype.args[0] not in {'i8', 'f8'} or dtype.state[1] != '<' or fortran:
            raise ValueError('Unexpected numeric format')
        offset, size = ranges[struct.unpack('<I', token)[0]]
        if np.prod(shape) * 8 != size:
            raise ValueError('Array length differs from shape')
        return np.memmap(path, dtype='<' + dtype.args[0], shape=shape, mode='r', offset=offset)

    blocks = []
    for block in records:
        if len(block.args) != 3 or type(block).__name__ != 'BlockCall':
            raise ValueError('Unexpected block')
        _, array, placement = block.args
        ix = np.arange(*placement.args) if type(placement).__name__ == 'slice' else numeric(placement)
        if ix.dtype.kind != 'i':
            raise ValueError('Placement must be integer')
        blocks.append((ix, numeric(array)))
    return cells, guides, blocks


SOURCES = {
    'cm': (
        'IGVFFI5769PLGK',
        394516172,
        '5f41dff8478740c8d71f66669d15343c',
        'IGVFFI4195JWSH',
        'ce817ff424f78f5ce93351a38afdea7c886273b5c3f7377e059ed6701c0b53fa',
        92760,
    ),
    'npc': (
        'IGVFFI8487QYZL',
        540005995,
        'c4e133e8ead6bb5219dfec323bd796c1',
        'IGVFFI0412HTWJ',
        '62af7a2c6fa9e7a42930e4226a725212f5a6b077fe833cc046165c26f19d7e18',
        127208,
    ),
}


def make(state, raw, out):
    name, n, md5, axis, axis_hash, ncells = SOURCES[state]
    path = raw / (name + 'pkl')
    with path.open('rb') as inp:
        if path.stat().st_size != n or hashlib.file_digest(inp, 'md5').hexdigest() != md5:
            raise ValueError('Original guide source failed its registry MD5 or length')
    obs = raw / (axis + '-obs.npz')
    if hashlib.sha256(obs.read_bytes()).hexdigest() != axis_hash:
        raise ValueError('Changed filtered observation axis')
    with np.load(obs) as f:
        filtered = f['barcodes'].tolist()
    cells, guides, blocks = decoded_blocks(path)
    if len(cells) != ncells or len(guides) != 528:
        raise ValueError('Different source data dimensions')
    bank, stats = single_assignments(cells, guides, blocks, filtered)
    np.savez_compressed(out, **bank)
    stats.update(
        state=state,
        source=name,
        source_registry_md5=md5,
        filtered_axis=axis,
        filtered_axis_sha256=axis_hash,
        source_block_shapes=[list(values.shape) for ix, values in blocks],
        filtered_suffix_counts=dict(Counter(bank['suffixes'].tolist())),
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    )
    out.with_suffix('.json').write_text(json.dumps(stats, sort_keys=True, indent=2) + '\n')
    print(
        state,
        stats['eligible'],
        'single guides',
        stats['filtered_target_counts'].get('NT'),
        'controls',
        stats['sha256'],
        flush=True,
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('state', choices=SOURCES)
    cli.add_argument('raw', type=Path)
    cli.add_argument('out', type=Path)
    a = cli.parse_args()
    make(a.state, a.raw, a.out)
