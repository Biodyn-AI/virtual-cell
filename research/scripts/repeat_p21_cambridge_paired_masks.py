"""Measure both segmentation-based percentile vectors for the same receiving nuclei."""
import inspect
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.stats import rankdata

from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def pair_objects(original, revised):
    """Match mutual largest pixel intersections, retaining pairs with IoU at least one-half."""
    reference_size = np.bincount(original.ravel())
    revised_size = np.bincount(revised.ravel())
    overlap = (original != 0) & (revised != 0)
    old = original[overlap].astype(np.int64)
    new = revised[overlap].astype(np.int64)
    keys, counts = np.unique(old * len(revised_size) + new, return_counts=True)
    old, new = np.divmod(keys, len(revised_size))
    first = np.zeros(len(reference_size), int)
    second = np.zeros(len(revised_size), int)
    # Sorting by ascending physical IDs and setting each winner only once fixes ties.
    for i in np.lexsort((new, old, -counts)):
        if not first[old[i]]:
            first[old[i]] = new[i]
        if not second[new[i]]:
            second[new[i]] = old[i]
    matched = np.zeros(len(reference_size), int)
    quality = np.zeros(len(reference_size))
    for a,b,n in zip(old,new,counts):
        union = int(reference_size[a]) + int(revised_size[b]) - int(n)
        if first[a] == b and second[b] == a and 2 * n >= union:
            matched[a] = b
            quality[a] = n / union
    return matched, quality


def project(stream):
    """Read one pair of optical masks at a time to keep the Linux worker under 250 MiB."""
    with zipfile.ZipFile(stream) as z:
        with np.load(io.BytesIO(z.read('packet'))) as b:
            ids, q, fields = b['ids'], b['q'], b['fields']
        revised = q.copy()
        match = np.zeros(len(q), np.int32)
        quality = np.zeros(len(q))
        for index, field in enumerate(sorted(set(fields))):
            selected = np.flatnonzero(fields == field)
            objects = np.array([int(key.rsplit('/',1)[1]) for key in ids[selected]])
            with np.load(io.BytesIO(z.read('old/' + str(index)))) as original, np.load(io.BytesIO(z.read('new/' + str(index)))) as updated:
                accepted, scores = pair_objects(original['labels'], updated['labels'])
                old = (rankdata(original['raw'],axis=0)-.5) / len(original['raw'])
                np.testing.assert_equal(old[objects-1], q[selected])
                match[selected] = accepted[objects]
                quality[selected] = scores[objects]
                keep = selected[match[selected] != 0]
                if len(keep):
                    new = (rankdata(updated['raw'],axis=0)-.5) / len(updated['raw'])
                    revised[keep] = new[match[keep]-1]
    out = io.BytesIO()
    np.savez_compressed(out, ids=ids, revised=revised, match=match, iou=quality)
    return out.getvalue()


def prepare(folder, adapter):
    main = folder.parent / 'p21_cambridge_external_93'
    alternative = folder.parent / 'p21_cambridge_mask_audit'
    old_source = main / 'cambridge_packet.npz'
    source_side = json.loads(old_source.with_suffix('.json').read_text())
    reference = json.loads((alternative / 'results.json').read_text())
    if source_side['packet'] != digest(old_source) or reference['held_p21_values_decoded']:
        raise ValueError('Different source or independent revision')
    with np.load(old_source) as bank:
        packet = {k:bank[k] for k in bank.files if k != 'raw'}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.write(old_source, 'packet')
        for index, field in enumerate(sorted(set(packet['fields']))):
            line, plate, well, number = field.split('/')
            stem = '_'.join([plate,well,number])
            for group, directory, sha in [('old',main,source_side['masks'][stem]),
                    ('new',alternative,reference['fields'][stem]['output'])]:
                path = directory / 'masks' / (stem + '.npz')
                if digest(path) != sha:
                    raise ValueError('Changed registered optical object')
                archive.write(path, group + '/' + str(index))
    source = ('import io,sys,zipfile,numpy as np\nfrom scipy.stats import rankdata\n'
              + inspect.getsource(pair_objects) + '\n' + inspect.getsource(project)
              + '\nsys.stdout.buffer.write(project(io.BytesIO(sys.stdin.buffer.read())))')
    received = remote(adapter, source, buffer.getvalue())
    pairs = folder / 'paired_objects.npz'
    pairs.write_bytes(received)
    with np.load(pairs) as b:
        np.testing.assert_equal(b['ids'], packet['ids'])
        other, match, iou = b['revised'], b['match'], b['iou']
    if np.any((match == 0) != (iou == 0)) or np.any((iou > 0) & (iou < .5)):
        raise ValueError('Nonreciprocal or insufficient overlap')
    np.testing.assert_equal(packet['q'][match==0],other[match==0])
    shift = abs(other-packet['q'])
    report = {}
    groups = np.array([k.split('/')[0] for k in packet['ids']])
    for name in sorted(set(groups)):
        select = groups == name
        agree = select & (match > 0)
        report[name] = dict(cells=int(select.sum()), matched=int(agree.sum()), median_iou=float(np.median(iou[agree])),
                          mean_absolute_percentile_shift_matched=shift[agree].mean(axis=0).tolist(),
                          mean_absolute_percentile_shift_all=shift[select].mean(axis=0).tolist())
    packet['q'] = (packet['q'] + other) / 2
    path = folder / 'cambridge_packet.npz'
    save_npz(path,packet)
    save_json(path.with_suffix('.json'),dict(packet=digest(path), source=digest(old_source), paired=digest(pairs),
              query_p21_read=0, registration=digest(folder/'registration.md'), alternative=digest(alternative/'results.json'),
              engine='ihor1 one core, 250 MiB', source_qc=report, primary_outcomes_present=(main/'cambridge_outcomes.npz').exists()))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
