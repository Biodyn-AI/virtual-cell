"""Extract single-guide WTC-11 barcode assignments without deserializing the source pickle or reading RNA."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import pickletools
import re

import numpy as np

PICKLE_SIZE = 588814134
PICKLE_MD5 = '79b30557b62d810f62457eb936d0cf00'
HEADER_SHA = '20a7e43611890830664b9cb7cb1f14aebf6dd160ef29d4de73f33f593c5225bc'
TRAILER_SHA = '5f742ba26726d4ec2669c9a56ffa377ecdd1a72dd05089243dae12e4340c5af8'
SHAPE = (137926, 531)
OFFSET = 341
BARCODE = re.compile(r'[ACGT]{16}-[1-4]')
GUIDE = re.compile(r'(?:[A-Za-z0-9._-]+:sg[0-9]+|non-targeting_[0-9]+)')


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def guide_matrix(path, roster):
    if path.stat().st_size != PICKLE_SIZE or digest(path, 'md5') != PICKLE_MD5:
        raise ValueError('Wrong IGVFFI5102YSIV source')
    with path.open('rb') as fp:
        header = fp.read(OFFSET)
        fp.seek(OFFSET + 8 * SHAPE[0] * SHAPE[1])
        trailer = fp.read()
    if hashlib.sha256(header).hexdigest() != HEADER_SHA or hashlib.sha256(trailer).hexdigest() != TRAILER_SHA:
        raise ValueError('Changed pinned NumPy i8 layout or dataframe axes')
    # genops only tokenizes bytes. Never run pickle.load or the pickle GLOBAL/REDUCE instructions.
    strings = [arg for op, arg, _ in pickletools.genops(trailer) if op.name in ('SHORT_BINUNICODE', 'BINUNICODE')]
    barcodes = np.asarray([s for s in strings if BARCODE.fullmatch(s)])
    guides = np.asarray([s for s in strings if GUIDE.fullmatch(s)])
    with gzip.open(roster, 'rt') as fp:
        labels = [line.rstrip().split('\t')[0] for line in fp][1:]
    if (len(barcodes), len(guides)) != SHAPE or len(set(barcodes)) != len(barcodes) or set(guides) - set(labels):
        raise ValueError('Barcode or guide labels disagree with source dimensions or the official roster')
    return barcodes, guides, np.memmap(path, dtype='<i8', mode='r', offset=OFFSET, shape=SHAPE)


def select(barcodes, guides, values, sobs, matrix):
    obs_ix = {name: j for j, name in enumerate(sobs)}
    mat_ix = {name: j for j, name in enumerate(matrix)}
    if len(obs_ix) != len(sobs) or len(mat_ix) != len(matrix) or set(sobs) - set(matrix):
        raise ValueError('Expression cell metadata is not unique or not covered by the original 10x matrix')
    rows, columns, umis = [], [], []
    positive_hist = Counter()
    for lo in range(0, len(barcodes), 2048):
        block = values[lo:lo + 2048]
        if np.any(block < 0):
            raise ValueError('Negative guide counts')
        positive = block > 0
        counts = positive.sum(axis=1)
        positive_hist.update(counts.tolist())
        single = np.flatnonzero(counts == 1)
        which = np.argmax(positive[single], axis=1)
        rows.extend(lo + single)
        columns.extend(which)
        umis.extend(block[single, which])
    rows, columns, umis = map(lambda x: np.asarray(x, dtype=np.int64), (rows, columns, umis))
    retained = np.array([barcodes[j] in obs_ix for j in rows], dtype=bool)
    names, labels = barcodes[rows[retained]], guides[columns[retained]]
    targets = np.array(['NT' if guide.startswith('non-targeting_') else guide.split(':')[0] for guide in labels])
    suffixes = np.array([barcode.rsplit('-', 1)[1] for barcode in names])
    bank = dict(barcodes=names, targets=targets, guides=labels, guide_values=umis[retained],
                suffixes=suffixes, h5ad_rows=np.array([obs_ix[b] for b in names]),
                matrix_rows=np.array([mat_ix[b] for b in names]))
    by_suffix = {s: dict(Counter(targets[suffixes == s].tolist())) for s in sorted(set(suffixes))}
    audit = dict(no_guides_all=positive_hist[0], one_guide_all=positive_hist[1],
                 multiple_guides_all=sum(v for k, v in positive_hist.items() if k > 1),
                 guide_occupancy_all=dict(sorted(positive_hist.items())), guide_barcodes=len(barcodes),
                 filtered_h5ad_cells=len(sobs), original_10x_cells=len(matrix),
                 all_guide_barcodes_in_h5ad=len(set(barcodes) & set(sobs)),
                 all_guide_barcodes_in_original_10x=len(set(barcodes) & set(matrix)),
                 singletons_outside_h5ad=int((~retained).sum()), eligible_singletons=len(names),
                 guide_columns=len(guides), target_genes=len(set(targets) - {'NT'}),
                 non_targeting=int((targets == 'NT').sum()), by_suffix_target=by_suffix,
                 min_retained_guide_umi=int(umis[retained].min()), max_retained_guide_umi=int(umis[retained].max()))
    return bank, audit


def barcode_axis(path_or_url, key):
    import h5py
    if str(path_or_url).startswith('https://'):
        import fsspec
        with fsspec.open(path_or_url, 'rb', block_size=1 << 20, cache_type='blockcache') as source:
            with h5py.File(source, 'r') as handle:
                return handle[key].asstr()[:].tolist()
    with h5py.File(path_or_url, 'r') as handle:
        return handle[key].asstr()[:].tolist()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pkl', type=Path)
    cli.add_argument('guides', type=Path)
    cli.add_argument('h5ad')
    cli.add_argument('h5')
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.suffix != '.npz':
        cli.error('output must end in .npz')
    barcodes, guides, matrix = guide_matrix(args.pkl, args.guides)
    filtered = barcode_axis(args.h5ad, 'obs/_index')
    original = barcode_axis(args.h5, 'matrix/barcodes')
    if len(filtered) != 137731 or len(original) != 292861:
        raise ValueError('Original WTC-11 observation axis dimensions changed')
    bank, audit = select(barcodes, guides, matrix, filtered, original)
    np.savez_compressed(args.output, **bank)
    audit.update(source_md5=PICKLE_MD5, source_sha256=digest(args.pkl, 'sha256'),
                 guide_roster_sha256=digest(args.guides, 'sha256'), npz_sha256=digest(args.output, 'sha256'),
                 h5ad_barcode_sha256=hashlib.sha256(('\n'.join(filtered) + '\n').encode()).hexdigest(),
                 original_barcode_sha256=hashlib.sha256(('\n'.join(original) + '\n').encode()).hexdigest(),
                 sources=['IGVFFI5102YSIV', 'IGVFFI7568FEHI', 'IGVFFI4463LVNM', 'IGVFFI7586HWIH'])
    args.output.with_suffix('.json').write_text(json.dumps(audit, indent=2, sort_keys=True) + '\n')
    print('Joined', len(bank['barcodes']), 'single-guide cells;', audit['non_targeting'], 'NT controls', flush=True)
