"""Extract only registered arrays for the Oxford and Cambridge antibody benchmarks."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from scripts.repeat_surface_data import input_order, BACKBONE, TARGETS

# Both deposited panels call the protein features AB_..., but use different antigen aliases.
ANTIGENS = {
    'Oxford': ('CD3 CD20 CD25 CD27 CD45RO CD69 CD57Recombinant CD127_IL_7Ra TIGIT_VSTM3 '
               'CD226_DNAM_1 CD279_PD_1 CD103 CD107a_LAMP_1 CD155_PVR CD275_B7_H2_ICOSL CD154 '
               'CD278_ICOS CD196_CCR6 CD185_CXCR5 CD1c CD4 CD8 CD14 CD19 CD56_NCAM CD45RA HLA_DR'),
    'Cambridge': ('CD3 CD20 CD25 CD27 CD45RO CD69 B3GAT1 IL7R TIGIT CD226 PD1 ITGAE LAMP1 PVR '
                  'ICOSLG CD40LG ICOS CCR6 CXCR5 CD1C CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR')
}
ANTIGENS = {site: ['AB_' + key for key in text.split()] for site, text in ANTIGENS.items()}
SOURCES = {'Oxford': ('oxford', 6409089483, '87c6b1a733ea1adc37c808d9a357de74'),
           'Cambridge': ('haniffa', 7187322881, 'add2501947c585ea6b6ef7429e4bd9f2')}


class Chain(io.RawIOBase):
    """Provide one seekable HDF5 view of a disk prefix and a separately downloaded suffix."""

    def __init__(self, path, tail=None):
        self.start = path.open('rb')
        self.pivot = path.stat().st_size
        self.end = tail.open('rb') if tail else None
        self.size = self.pivot + (tail.stat().st_size if tail else 0)
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer):
        length = 0
        while length < len(buffer) and self.position < self.size:
            if self.position < self.pivot:
                src, base, stop = self.start, 0, self.pivot
            else:
                src, base, stop = self.end, self.pivot, self.size
            src.seek(self.position - base)
            n = src.readinto(memoryview(buffer)[length:length + stop - self.position])
            if n == 0:
                raise IOError('Truncated source')
            length += n
            self.position += n
        return length

    def close(self):
        self.start.close()
        if self.end:
            self.end.close()
        super().close()


def map_panel(site, labels, antibody):
    names = [name if valid else '' for name, valid in zip(labels, antibody)]
    wrong = [key for key in ANTIGENS[site] if names.count(key) != 1]
    if wrong:
        raise ValueError(f'Unresolved {site} antibodies {wrong}')
    return [names.index(k) for k in ANTIGENS[site]]


def project(group, shape, rows, columns, chunk=4096):
    """Convert only the selected cells and columns to dense counts."""
    ptr = group['indptr'][:]
    values, indices = group['data'], group['indices']
    table = np.empty((len(rows), len(columns)), dtype=np.int32)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    for first in range(0, shape[0], chunk):
        last = min(first + chunk, shape[0])
        lo, hi = np.searchsorted(sorted_rows, [first, last])
        if lo == hi:
            continue
        take = order[lo:hi]
        span = slice(ptr[first], ptr[last])
        block = csr_matrix((values[span], indices[span], ptr[first:last+1] - ptr[first]),
                           shape=(last - first, shape[1]))
        selected = block[rows[take] - first][:, columns].toarray()
        if not (np.isfinite(selected).all() and selected.min() >= 0 and
                np.equal(selected, np.round(selected)).all()):
            raise ValueError('Expected raw nonnegative tag counts')
        table[take] = selected
    return table


def choose(site, people, samples, barcodes, backbone):
    candidates = {}
    valid = backbone.sum(1) > 0
    for sample in sorted(set(samples)):
        rows = np.flatnonzero(samples == sample)
        if len(set(people[rows])) != 1:
            raise ValueError('A specimen key spans multiple participants')
        donor = people[rows[0]]
        n = int(valid[rows].sum())
        if n >= 896 and (donor not in candidates or n > candidates[donor][0]):
            candidates[donor] = (n, sample, rows)
    selection = {}
    for donor, (_, sample, rows) in sorted(candidates.items()):
        namespace = f'{site}/{donor}/{sample}'
        order = input_order(namespace, barcodes[rows], backbone[rows])
        selection[donor] = (sample, rows[order[:896]])
    return selection


def column(group, key):
    values = group[key][:]
    if key not in group['__categories']:
        return values.astype(str)
    labels = group['__categories'][key][:].astype(str)
    return np.where(values >= 0, labels[values], '')


def population(obs, site):
    if site == 'Oxford':
        keep = column(obs, 'Institute') == 'Oxford'
        people, samples, pools = (column(obs, k) for k in ('COMBAT_ID', 'scRNASeq_sample_ID', 'Pool_ID'))
    else:
        keep = ((column(obs, 'Site') == 'Cambridge') & (column(obs, 'Resample') == 'Initial')
                & np.isin(column(obs, 'time_after_LPS'), ['', 'nan']))
        people, samples = (column(obs, k) for k in ('patient_id', 'sample_id'))
        pools = np.array([s.split('_')[0] for s in samples])
    if np.any(people[keep] == '') or np.any(samples[keep] == ''):
        raise ValueError('Missing sample key')
    rows = np.flatnonzero(keep)
    ids = obs[obs.attrs['_index']][:].astype(str)
    return rows, people[rows], samples[rows], pools[rows], ids[rows]


def extract(h, root, site, raw_sha, outcomes):
    annotations = column(h['var'], 'feature_types')
    labels = h['var']['_index'][:].astype(str)
    markers = map_panel(site, labels, annotations == 'Antibody Capture')
    rows, people, samples, pools, ids = population(h['obs'], site)
    raw = h['layers/raw']
    shape = tuple(raw.attrs['shape'])
    x = project(raw, shape, rows, markers[:20])
    chosen = choose(site, people, samples, ids, x)
    segment = slice(128, None) if outcomes else slice(None, 128)
    selected = np.concatenate([rows[ix[segment]] for _, ix in chosen.values()])
    target = project(raw, shape, selected, markers[20:]).reshape(len(chosen), -1, 7)
    folder = root / ('outcomes' if outcomes else 'calibration')
    folder.mkdir(exist_ok=True)
    metadata = dict(site=site, archive_sha256=raw_sha, mapping=dict(zip(BACKBONE + TARGETS, ANTIGENS[site])),
                    initial=len(set(people)), excluded=len(set(people)) - len(chosen), donors={})
    for j, (person, (sample, ix)) in enumerate(chosen.items()):
        token = hashlib.sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
        name = f'{site}-{token}'
        assert len(set(pools[ix])) == 1
        metadata['donors'][name] = dict(pool=str(pools[ix[0]]), sample_sha256=hashlib.sha256(
            sample.encode()).hexdigest(), count=int((samples == sample).sum()))
        ref, query = ix[:128], ix[128:]
        record = dict(ids=ids[query], y=target[j])
        if outcomes:
            with np.load(root / 'calibration' / (name + '.npz')) as original:
                np.testing.assert_array_equal(original['ids'], record['ids'])
                np.testing.assert_array_equal(original['query'], x[query])
        else:
            record.update(x=x[ref], reference_ids=ids[ref], query=x[query])
        path = folder / (name + '.npz')
        if path.exists():
            with np.load(path) as previous:
                for key in record:
                    np.testing.assert_array_equal(previous[key], record[key])
        else:
            np.savez_compressed(path, **record)
    info = root / (site + '.json')
    if info.exists():
        assert json.loads(info.read_text()) == metadata
    else:
        info.write_text(json.dumps(metadata, indent=2) + '\n')
    print(site, len(chosen), 'donors', len(set(v['pool'] for v in metadata['donors'].values())),
          'pool codes', flush=True)


def run(root, site, tail, outcomes):
    if outcomes:
        receipt = json.loads((root / 'issued.json').read_text())
        assert receipt['release'] == hashlib.sha256((root / 'issued.sha256').read_bytes()).hexdigest()
    filename, size, expected = SOURCES[site]
    with Chain(root / 'sources' / (filename + '.h5ad'), tail) as stream:
        assert stream.size == size
        sha, md5 = hashlib.sha256(), hashlib.md5()
        while block := stream.read(8 * 1024**2):
            sha.update(block)
            md5.update(block)
        if md5.hexdigest() != expected:
            raise ValueError(f'Archive differs from published MD5 {md5.hexdigest()}')
        print(site, 'verified', sha.hexdigest(), flush=True)
        stream.seek(0)
        with h5py.File(stream, 'r') as h:
            extract(h, root, site, sha.hexdigest(), outcomes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('site', choices=tuple(SOURCES))
    parser.add_argument('--tail', type=Path)
    parser.add_argument('--outcomes', action='store_true')
    args = parser.parse_args()
    run(args.root, args.site, args.tail, args.outcomes)
