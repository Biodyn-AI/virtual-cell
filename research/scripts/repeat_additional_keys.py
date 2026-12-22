"""Blinded source keys for the 7→6 Miami and Melbourne antibody panels.

Only public metadata and prefetch JSON sidecars are opened here. The extraction
caller must verify each actual archive against its registered SHA-256 before use.
"""
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np


SITES = ('Miami', 'Melbourne')
INPUTS = ('CD3', 'CD25', 'CD27', 'CD45RO', 'CD69', 'CD127', 'CD279')
TARGETS = ('CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA')
METADATA_SHA256 = '3e87c1ec0488768a2281af45e63677f93953befd3d21983a7a67e8cc6162bbb9'
SIDECARS_SHA256 = 'ffe30cbb822a1bcebb1a24c57b437f5416527ad776fa2c8b6c2459c53d3df41b'


def assign_hto(counts, tags):
    """Return one day-zero donor label or '' per row of cells × 13 HTO counts.

    All 13 tags compete before the blank labels for controls and later visits
    are applied. A leading day-seven signal can never fall back to day zero.
    """
    x = np.asarray(counts)
    if (x.ndim != 2 or x.shape[1] != 13 or x.dtype.kind not in 'iu'
            or np.any(x < 0) or np.any(x > np.iinfo(np.int32).max)):
        raise ValueError('Expected cells by 13 nonnegative integer tag counts')
    if (len(tags) != 13 or not all(isinstance(t, str) for t in tags)
            or sum(bool(t) for t in tags) != 6 or len(set(tags)) != 7):
        raise ValueError('Expected six distinct baseline names and seven blank labels')
    x = x.astype(np.int64, copy=False)
    second, top = np.partition(x, -2, axis=1)[:, -2:].T
    keep = (top >= 10) & (top > second) & (top >= 4*second) & (2*top >= x.sum(axis=1))
    return np.where(keep, np.asarray(tags)[x.argmax(axis=1)], '')


def _metadata(pack):
    manifest = (pack/'SHA256SUMS').read_bytes()
    if sha256(manifest).hexdigest() != METADATA_SHA256:
        raise ValueError('Unregistered source metadata')
    hashes = {line[66:]: line[:64] for line in manifest.decode().splitlines()}

    def table(name):
        blob = (pack/name).read_bytes()
        if sha256(blob).hexdigest() != hashes[name]:
            raise ValueError(f'Changed source metadata {name}')
        if name.endswith('.gz'):
            blob = gzip.decompress(blob)
        text = io.StringIO(blob.decode('utf-8-sig'))
        return list(csv.DictReader(text, delimiter='\t' if name.endswith('.tsv') else ','))

    return table


def _miami_reference(table, panel):
    """Resolve the three PTPRC labels by matching antibody tags across references."""
    catalog = table('dictionaries/GSE334503_feature_reference_ADT.csv.gz')
    miami = table('dictionaries/GSE328561_feature_reference.csv.gz')
    tags = {r['sequence']:r for r in catalog}
    by_id = {r['id']:r for r in miami}
    tag_to_id = {r['sequence']:r['id'] for r in miami}
    if (len(tags) != 137 or len(by_id) != 137 or set(tags) != set(tag_to_id)
            or len(catalog) != 137 or len(miami) != 137):
        raise ValueError('Expected one-to-one coverage of 137 antibody tags')
    for m in panel:
        entry = by_id[m['miami_328561_id']]
        ref = tags[entry['sequence']]
        if (entry['name'] != m['miami_328561_name'] or ref['id'] != m['melbourne_id']
                or ref['name'].split()[0] != m['marker']):
            raise ValueError('Cross-study antibody key mismatch')
    return tag_to_id


def _miami_markers(item, panel, tag_to_id):
    height, width = item['shape']
    if width != item['barcodes'] or width <= 0:
        raise ValueError('Miami barcode dimension mismatch')
    found = {}
    for pos, key, label in item['rows']:
        # A single GSE328561 sample uses plain C-numbers. The other 17
        # have a gene name and a tag suffix. Their PTPRC names repeat.
        code = tag_to_id.get(key.rsplit('_', 1)[1]) if '_' in key else key
        if code in found or not 0 <= pos < height:
            raise ValueError('Duplicate or malformed Miami antibody')
        found[code] = pos, label
    if set(found) != set(tag_to_id.values()) or len({v[0] for v in found.values()}) != len(found):
        raise ValueError('Incomplete or ambiguous Miami feature rows')
    positions = []
    for marker in panel:
        pos, label = found[marker['miami_328561_id']]
        if label.removesuffix('_TotalSeqC') != marker['miami_328561_name']:
            raise ValueError('Feature alias conflicts with Miami antibody tag')
        positions.append(pos)
    return positions


def _melbourne(records, panel, mapping):
    labels = records['features']['rows']
    shape = 150, records['barcodes']['barcodes']
    matrix = records['matrix']
    if (matrix['header'] != '%%MatrixMarket matrix coordinate integer general'
            or tuple(matrix['shape'][:2]) != shape or len(labels) != 150 or shape[1] <= 0):
        raise ValueError('Melbourne structural mismatch')
    markers = [int(m['melbourne_index_0']) for m in panel]
    hto = [int(r['feature_index_0']) for r in mapping]
    if (hto != list(range(137, 150)) or labels[137:] != [[r['feature']] for r in mapping]
            or [labels[i] for i in markers] != [[m['melbourne_feature']] for m in panel]):
        raise ValueError('Changed Melbourne marker or HTO order')
    tags = tuple(r['public_donor_label'] if r['visit']=='Day0postVax' else '' for r in mapping)
    people = tuple(t for t in tags if t)
    paired = {r['public_donor_label'] for r in mapping if r['visit']=='Day7postVax'}
    if (len(people) != 6 or len(paired) != 6 or set(people) != paired
            or sum(r['feature']=='Ctrl' and not r['visit'] for r in mapping) != 1):
        raise ValueError('Expected six paired participants and one control')
    return dict(shape=shape, markers=markers, people=people, hto=hto, tags=tags)


def inventory(sources, metadata=None):
    """Return one entry per GEX-file GSM in Miami and per ADT batch GSM in Melbourne.

    Miami batch denotes release series. The physical sequencing batch is unknown.
    URLs and digests are keyed by file type. All row coordinates are zero-based.
    """
    root = Path(sources)
    table = _metadata(Path(metadata) if metadata else root.with_name('2026-12-14-panel-screen-extra'))
    panel = table('markers.tsv')
    if tuple(m['marker'] for m in panel) != INPUTS+TARGETS:
        raise ValueError('Changed marker ordering')
    tag_to_id = _miami_reference(table, panel)
    sidecars, result = {}, {}

    def add(site, gsm, batch, files, mapping):
        urls = {kind:url for kind, url, size in files}
        records = {}
        for kind, url, size in files:
            name = Path(url).name+'.json'
            obj = json.loads((root/site/name).read_bytes())
            if obj['url'] != url or obj['size'] != int(size) or name in sidecars:
                raise ValueError('Changed or repeated source')
            sidecars[name] = records[kind] = obj
        hashes = {k:v['sha256'] for k, v in records.items()}
        if site == 'Miami':
            obj = records['h5']
            selection = dict(shape=tuple(obj['shape']), markers=_miami_markers(obj, panel, tag_to_id),
                             people=(mapping['provisional_donor'],), hto=[], tags=())
        else:
            selection = _melbourne(records, panel, mapping)
        result[gsm] = dict(site=site, batch=batch, urls=urls, sha256=hashes, **selection)

    # The pinned crosswalk collapses CP3M/CP003 etc. Keep only the early visit
    # of each participant, excluding all ten later visits even as fallbacks.
    for row in table('miami.tsv'):
        if row['retain_candidate']=='1' and row['age'] in ('1m', '2m'):
            add('Miami', row['gex_gsm'], row['series'], [('h5', row['counts_url'], row['listed_bytes'])], row)
    files, tags = table('melbourne_files.tsv'), table('melbourne.tsv')
    for gsm, batch in sorted({(r['gsm'], r['batch']) for r in files}):
        group = [(r['kind'], r['url'], r['listed_bytes']) for r in files if r['gsm']==gsm]
        add('Melbourne', gsm, batch, group, [r for r in tags if r['gsm']==gsm and r['batch']==batch])
    for site, count in zip(SITES, (18, 30)):
        people = [p for r in result.values() if r['site']==site for p in r['people']]
        if len(people) != count or len(set(people)) != count:
            raise ValueError(f'Missing or repeated {site} participant')
    content = json.dumps(sidecars, sort_keys=True, separators=(',', ':')).encode()
    if sha256(content).hexdigest() != SIDECARS_SHA256:
        raise ValueError('Unregistered prefetch records')
    return result
