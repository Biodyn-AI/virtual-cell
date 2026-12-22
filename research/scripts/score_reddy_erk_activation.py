"""Read the Reddy proximity-ligation figure and original doubly phosphorylated ERK peptide reporters."""
import argparse
import base64
from collections import defaultdict
import gzip
import json
from math import log2
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

import numpy as np

from extract_myc_raw_spectra import reporter_levels
from score_flat90_transfer import RESULTS, read_json, require, save, sha

CHANNELS = ('126','127C','127N','128C','128N','129C','129N','130C','130N')
SEAL = RESULTS / 'mapk_acute_clock_seal.json'


def binary_values(node):
    precision = node.get('precision')
    endian = node.get('endian')
    require(precision in ('32','64') and endian in ('little','big'), 'Unexpected native array layout')
    dtype = ('<' if endian == 'little' else '>') + ('f4' if precision == '32' else 'f8')
    values = np.frombuffer(base64.b64decode(node.text), dtype=dtype)
    # These submitted PRIDE mzData files store the decoded byte count in length.
    # Standard mzData producers can instead report the number of values.
    require(int(node.get('length')) in (len(values), values.nbytes) and np.isfinite(values).all(),
            'Incomplete native spectrum')
    return values


def channel_series(ions):
    # Figure 1A places each C channel before its N partner in time order. The pooled channel is 131.
    return [ions[c] for c in CHANNELS]


def sorted_reporters(masses, intensities):
    require(len(masses) == len(intensities) and np.isfinite(masses).all() and np.isfinite(intensities).all()
            and np.all(intensities >= 0.), 'Invalid native peak arrays')
    # The deposited peak lists contain separately ordered blocks. Reorder paired entries for the mass-window lookup.
    order = np.argsort(masses, kind='stable')
    return reporter_levels(masses[order], intensities[order])


def circle_y(mask, x, top, bottom):
    scores = []
    yy, xx = np.mgrid[-8:9, -8:9]
    disk = xx**2 + yy**2 <= 6**2
    ring = (xx**2 + yy**2 >= 7**2) & (xx**2 + yy**2 <= 8**2)
    for y in range(top, bottom):
        cut = mask[y-8:y+9,x-8:x+9]
        scores.append(float(cut[disk].mean() - .35 * cut[ring].mean()))
    require(max(scores) >= .6, 'No filled ERK marker')
    return float(np.mean([top+i for i,v in enumerate(scores) if v == max(scores)]))


def image_observations(path):
    from PIL import Image
    require(sha(path) == '237da28b54f776578c8c8f4089c62a96a7ed720b713c8b0e7bea9de95bd82ccc', 'Different PLA figure')
    rgb = np.asarray(Image.open(path).convert('RGB'), dtype=np.int16)
    require(rgb.shape == (1004,796,3), 'Unexpected PLA coordinates')
    red, green, blue = rgb.transpose(2,0,1)
    centers = {}
    for gap in (45,65,85):
        mask = (red > 105) & (red-green > gap) & (red-blue > gap)
        centers[gap] = [circle_y(mask,x,570,907) for x in (184,264,665)]
    # The labeled 0, 50 and 100 percent grid marks are at rows 915, 776 and 637.
    plotted = [(915-y)/2.78 for y in centers[65]]
    return dict(seconds=[0,10,60], red_centers_y=centers, axis_ticks_y=[915,776,637],
                percent=plotted, fold_from_own_baseline=[v/plotted[0] for v in plotted],
                two_pixel_fold_interval=[[(915-y-2)/(915-centers[65][0]+2),(915-y+2)/(915-centers[65][0]-2)]
                                         for y in centers[65][1:]])


def read_run(path, enrolled):
    ids = {int(row['spectrum'].split('=')[-1]): row for row in enrolled}
    require(len(ids) == len(enrolled), 'Duplicate selected spectrum')
    spectra, annotations = {}, set()
    with gzip.open(path) as stream:
        for _, element in ET.iterparse(stream):
            if element.tag == 'spectrum':
                number = int(element.get('id'))
                if number in ids:
                    masses = binary_values(element.find('./mzArrayBinary/data'))
                    intensities = binary_values(element.find('./intenArrayBinary/data'))
                    ions = sorted_reporters(masses, intensities)
                    spectra[number] = dict(ions=channel_series(ions), bridge=ions['131N'], peaks=len(masses),
                                           sequence=ids[number]['sequence'], accession=ids[number]['gene'])
                element.clear()
            elif element.tag == 'PeptideItem':
                scan = element.findtext('SpectrumReference')
                if scan is not None and int(scan) in ids:
                    row = ids[int(scan)]
                    mods = {m.findtext('ModLocation')+'-'+m.findtext('ModAccession') for m in element.findall('ModificationItem')}
                    if element.findtext('Sequence') == row['sequence'] and mods == set(row['mods'].split(',')):
                        annotations.add(int(scan))
                element.clear()
    require(set(spectra) == set(ids) == annotations, 'Quantified scans and submitted dual-site identifications differ')
    eligible = [v['ions'] for v in spectra.values() if min(v['ions']) > 0]
    ratios = [median([log2(v[i]/v[0]) for v in eligible]) for i in range(9)] if eligible else None
    return dict(spectra=spectra, complete_reporter_spectra=len(eligible), median_log2_response=ratios)


def score(directory):
    signed = read_json(SEAL)
    tightened = RESULTS / 'mapk_acute_clock_tight.json.gz'
    require(all(sha(RESULTS/n) == h for n,h in signed['forecasts'].items()), 'Changed frozen MAPK trajectories')
    prediction = read_json(tightened)['profiles']
    receipts = json.loads((directory/'native-xml-receipts.json').read_bytes())
    registry = json.loads((directory/'dual-site-spectra-registration.json').read_bytes())
    require(len(registry)==9 and len(receipts)==4 and sha(directory/'pnas.1521288113fig01.jpg') ==
            'edc7abd2ff1075caaf19642b8e379b4e412f6416ebf87522d96c480794b3c09a', 'Changed peptide or channel enrollment')
    runs = {}
    by_dose = defaultdict(list)
    for name, receipt in receipts.items():
        source = directory/'eligible-xml'/name
        require(sha(source)==receipt['sha256'] and receipt['catalog_bytes']==receipt['uncompressed_bytes'], 'Changed native XML')
        runs[name] = read_run(source, [r for r in registry if r['xml'] == name])
        dose = float(name[1:name.index('R')].replace('point','.'))
        if runs[name]['median_log2_response'] is not None:
            by_dose[dose].append(runs[name]['median_log2_response'])
    pla = image_observations(directory/'pnas.1521288113sfig04.jpg')
    def curve(arm,dose):
        levels = prediction[arm]['Reddy'][str(dose)]['ppERK']
        return np.log2(np.asarray(levels)/levels[0])
    for arm in prediction:
        predicted = curve(arm,20.)[[0,1,6]]
        pla[arm] = dict(predicted_fold=(2**predicted).tolist(), mae_log2=float(np.mean(
            np.abs(predicted[1:] - np.log2(pla['fold_from_own_baseline'][1:])))))
    spectra = {}
    for dose, replicates in by_dose.items():
        observed = np.mean(replicates,axis=0)
        spectra[str(dose)] = dict(replicates=len(replicates), observed_log2=observed.tolist(),
                                  mae_log2={arm:float(np.mean(np.abs(curve(arm,dose)[1:]-observed[1:]))) for arm in prediction})
    return dict(PLA=pla, registered_spectrum_runs=runs, dose_scores=spectra,
                source_sha256={p.name:sha(p) for p in (tightened,SEAL,directory/'dual-site-spectra-registration.json',
                    directory/'native-xml-receipts.json',directory/'pnas.1521288113sfig04.jpg',Path(__file__))})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    args = cli.parse_args()
    save(RESULTS/'reddy_erk_held_response.json.gz',score(args.directory))
