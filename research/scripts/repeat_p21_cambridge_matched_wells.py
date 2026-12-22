"""Measure optical agreement on the exact four imaged fields contributing to each author well."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import spearmanr
import tifffile

from repeat_p21_cambridge_glare import paired_error
from repeat_p21_cambridge_nuclei import check_manifest, measure, nuclear_labels
from repeat_p21_cambridge_source import fetch, image_names
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def read(path):
    return json.loads(path.read_text())


def field_sums(nuclei):
    prb, dna, area = nuclei.T
    densities = dna * 1.3**2 / area
    return np.array([len(nuclei), area.sum(), densities.sum(), prb.sum()])


def well_estimate(fields):
    counts, area, dna, prb = np.sum(fields, axis=0)
    if not counts:
        raise ValueError('No identified nuclei in sampled fields')
    return np.array([4 * counts / len(fields), area / counts, dna / counts, prb / counts])


def acquire(folder, source):
    primary = folder.parent / 'p21_cambridge_external_93'
    original = primary / 'field_geometry.json'
    plates = {}
    jobs = []
    for plate, group in read(original)['plates'].items():
        metadata = primary / 'native' / plate / 'MeasurementData.mlf'
        if digest(metadata) != group['records'][metadata.name]:
            raise ValueError('Changed native field coordinates')
        index = ET.parse(metadata).getroot()
        acquired = {(r['well'], r['field']) for r in group['fields']}
        rows = []
        for well in sorted({r['well'] for r in group['fields']}):
            line = next(r['line'] for r in group['fields'] if r['well'] == well)
            for number in range(1, 5):
                if (well, number) in acquired:
                    continue
                channels = image_names(index, plate, well, number)
                rows.append(dict(plate=plate, line=line, well=well, field=number, channels=channels))
                jobs.extend((plate, channels[k]['file']) for k in ('1', '2'))
        plates[plate] = dict(fields=rows)
    catalogue = source / 'independent_file_manifest.tsv'
    if len(jobs) != 224 or check_manifest(dict(plates=plates), catalogue) != 448:
        raise ValueError('The complementary fields previously contributed to the primary selection')
    geometry = folder / 'complementary_fields.json'
    save_json(geometry, dict(plates=plates, primary=digest(original), catalogue=digest(catalogue),
                            registration=digest(folder / 'registration.md')))

    def transfer(job):
        plate, name = job
        path = folder / 'native' / plate / name
        fetch(path, 'p21/' + plate + '/' + name)
        return name, digest(path)

    with ThreadPoolExecutor(max_workers=3) as pool:
        sums = dict(pool.map(transfer, jobs))
    save_json(folder / 'source_images.json', dict(geometry=digest(geometry), images=sums, p21_values_decoded=0))


def analyze(folder):
    primary = folder.parent / 'p21_cambridge_external_93'
    glare = folder.parent / 'p21_cambridge_mask_audit'
    audit = read(primary / 'measurement_audit.json')
    old = read(primary / 'cambridge_packet.json')['masks']
    capped = read(glare / 'results.json')['fields']
    additional = folder / 'complementary_fields.json'
    raw_source = read(folder / 'source_images.json')
    unavailable = read(folder / 'confirmed_incomplete_images.json')
    for name, routes in unavailable.items():
        if len({r['request'] for r in routes}) != 2 or any(r['sha256'] != raw_source['images'][name] for r in routes):
            raise ValueError('Missing independent acquisition evidence for truncated image')
    if raw_source['geometry'] != digest(additional) or raw_source['p21_values_decoded']:
        raise ValueError('Changed complementary field identity')
    methods = ('original', 'capped')
    wells = defaultdict(lambda: {m: defaultdict(list) for m in methods})
    checksums = {}
    for half, geometry in [('initial', primary / 'field_geometry.json'), ('complement', additional)]:
        for plate, group in read(geometry)['plates'].items():
            for record in group['fields']:
                well, number = record['well'], record['field']
                stem = f'{plate}_{well}_{number}'
                if half == 'initial':
                    for method, site, expected in [('original', primary, old[stem]), ('capped', glare, capped[stem]['output'])]:
                        path = site / 'masks' / (stem + '.npz')
                        if digest(path) != expected:
                            raise ValueError(stem)
                        with np.load(path) as bank:
                            wells[(plate, well)][method][half].append(field_sums(bank['raw']))
                    continue
                images = [folder / 'native' / plate / record['channels'][str(k)]['file'] for k in (1, 2)]
                for path in images:
                    if raw_source['images'][path.name] != digest(path):
                        raise ValueError('Complementary image changed')
                mask_folder = folder / 'masks'
                mask_folder.mkdir(exist_ok=True)
                paths = {m: mask_folder / (stem + '_' + m + '.npz') for m in methods}
                registration = folder / 'registration.md'
                checks = dict(registration=digest(registration), pipeline=digest(Path(__file__)),
                              nuclei_pipeline=digest(Path(__file__).with_name('repeat_p21_cambridge_nuclei.py')),
                              images=[raw_source['images'][p.name] for p in images])
                note = mask_folder / (stem + '.json')
                if not note.exists():
                    dna = tifffile.imread(images[0])
                    try:
                        prb = tifffile.imread(images[1])
                    except ValueError:
                        if images[1].name not in unavailable:
                            raise
                        # The deposited pRB frame is truncated. DNA alone identifies and sizes every nucleus.
                        prb = np.zeros_like(dna)
                    if dna.dtype != np.uint16 or prb.dtype != np.uint16 or dna.shape != (1076,1276) or dna.shape != prb.shape:
                        raise ValueError('Native optical fields differ')
                    for method, path in paths.items():
                        optical = dna if method == 'original' else np.minimum(dna, np.percentile(dna, 99.8))
                        labels = nuclear_labels(optical)
                        raw = measure(labels, dna, prb)
                        if images[1].name in unavailable:
                            raw[:,0] = np.nan
                        save_npz(path, dict(labels=labels, raw=raw))
                    save_json(note, dict(inputs=checks, outputs={m: digest(p) for m,p in paths.items()}))
                receipt = read(note)
                # The first 75 intact fields were issued by the original implementation, before a truncated pRB frame was encountered.
                prior = folder / 'previous_matched_wells.py'
                prior_hash = '58f4c0929e78d22bafa721493c9e32abe03aabd2880e3136c206b232493fbaaf'
                acceptable = [checks]
                if images[1].name not in unavailable and prior.exists() and digest(prior) == prior_hash:
                    acceptable.append({**checks, 'pipeline': prior_hash})
                if receipt['inputs'] not in acceptable:
                    raise ValueError('Different mask or original intensity inputs')
                for m, path in paths.items():
                    if digest(path) != receipt['outputs'][m]:
                        raise ValueError('Changed mask')
                    with np.load(path) as bank:
                        wells[(plate,well)][m][half].append(field_sums(bank['raw']))
                checksums[stem] = digest(note)
    descriptions = []
    for (plate, well), by_method in sorted(wells.items()):
        key = plate + '/' + well
        author = audit['measurements'][key]
        entry = dict(plate=plate, well=well, line=author['line'], author=author['author'])
        for m in methods:
            halves = by_method[m]
            if [len(halves[k]) for k in ('initial', 'complement')] != [2,2]:
                raise ValueError('The published well requires four physical images')
            groups = {**halves, 'full': halves['initial'] + halves['complement']}
            entry[m] = {k: [float(x) if np.isfinite(x) else None for x in well_estimate(v)] for k,v in groups.items()}
        np.testing.assert_allclose(entry['original']['initial'], author['native'], rtol=1e-12)
        descriptions.append(entry)
    summaries = {}
    rng = np.random.default_rng(93099)
    for name in ('both', 'HMEC', 'MCF7'):
        rows = [r for r in descriptions if name == 'both' or r['line'] == name]
        stats = {}
        for m in methods:
            stats[m] = {}
            for j, metric in enumerate(('nuclei','area','mean_dna','mean_prb')):
                complete = [r for r in rows if r[m]['full'][j] is not None]
                reference = np.array([r['author'][j] for r in complete])
                halves = {k: np.array([r[m][k][j] for r in complete]) for k in ('initial','complement','full')}
                out = {k: dict(spearman=float(spearmanr(reference, v).statistic),
                               median_ratio=float(np.median(v/reference)),
                               mean_absolute_relative_error=float(np.mean(abs(v/reference-1))))
                       for k,v in halves.items()}
                out['half_to_half_spearman'] = float(spearmanr(halves['initial'], halves['complement']).statistic)
                out['complete_wells'] = len(complete)
                out['unavailable_wells'] = [r['plate'] + '/' + r['well'] for r in rows if r[m]['full'][j] is None]
                for k in ('initial','complement'):
                    paired = [dict(line=r['line'], plate=r['plate'], author=r['author'],
                                   legacy=r[m][k], updated=r[m]['full']) for r in complete]
                    out[k + '_to_full'] = paired_error(paired, j, rng)
                stats[m][metric] = out
        summaries[name] = stats
    save_json(folder / 'results.json', dict(wells=descriptions, summary=summaries, newly_segmented_fields=checksums,
              registration=digest(folder/'registration.md'), source=digest(folder/'source_images.json'),
              unavailable_images=unavailable, p21_values_decoded=0))


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[0] == 'acquire':
        acquire(Path(args[1]), Path(args[2]))
    elif args[0] == 'analyze':
        analyze(Path(args[1]))
    else:
        raise ValueError(args[0])
