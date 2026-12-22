"""Read age-aligned DHB measurements from three unmodified public imaging studies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


AGES = (2, 4, 6, 9, 12, 15)


def measurements(signal, cadence):
    """Use only the one-hour trailing interval wholly inside this daughter's track."""
    readings = np.full(len(AGES), np.nan)
    for column, age in enumerate(AGES):
        end = age * cadence
        if end >= len(signal):
            continue
        interval = signal[end - cadence + 1:end + 1]
        valid = interval[np.isfinite(interval)]
        if len(valid) >= int(np.ceil(0.6 * cadence)):
            readings[column] = np.median(valid)
    return readings


def training_subset(ids, wells, readings, limit):
    chosen = []
    for well in np.unique(wells):
        eligible = np.flatnonzero((wells == well) & np.isfinite(readings).all(axis=1))
        chosen.extend(sorted(eligible, key=lambda i: hashlib.sha256(ids[i].encode()).digest())[:limit])
    return np.array(chosen, int)


def min_rows(folder):
    from scipy.io import loadmat
    from division_counts import ledger

    files = sorted(folder.glob('cellinfo_*.mat'))
    if len(files) != 8:
        raise ValueError('Expected two fields for each of four Min wells')
    for path in files:
        tracks = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=['cells'])['cells']
        visible, birth, _, division, _, _, _ = ledger(tracks)
        well = path.stem.rsplit('_', 1)[0]
        for i in np.flatnonzero(birth >= 0):
            end = int(division[i] if division[i] >= 0 else tracks[i].trace_end)
            segment = tracks[i].raw[birth[i]:end]
            # Columns 13 and 11 are the raw cytoplasmic and nuclear reporter, respectively.
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = segment[:, 12] / segment[:, 10]
            ratio[(~visible[i, birth[i]:end]) | (ratio <= 0)] = np.nan
            yield f'{path.stem}/{i + 1}', well, measurements(ratio, 5)


def arora_rows(folder, retinal):
    from mammary_clock_external import FILES, read_source

    seen = set()
    for group, name in FILES.items():
        path = folder / (name.replace('mcf10_', 'rpehtert_') if retinal else name)
        for signal, cell in read_source(path, group, retinal):
            if cell['fingerprint'] in seen:
                continue
            seen.add(cell['fingerprint'])
            # The final recorded frame is the subsequent telophase.
            yield cell['id'], group, measurements(signal[:cell['end_frame']], 3 if retinal else 5)


def cornwell_rows(path):
    from openpyxl import load_workbook
    from daughter_reporter_source import ARMS, SHEETS, paired_cells

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for arm, sheet in zip(ARMS, SHEETS):
            for ident, birth, division, _, signal, _ in paired_cells(book, sheet):
                if not -12 <= birth <= 0:
                    continue
                start = round((birth + 12) * 5)
                stop = len(signal) if division is None else round((division + 12) * 5)
                if start >= stop:
                    raise ValueError(f'Invalid daughter interval for {arm} / {ident}')
                segment = signal[start:stop].copy()
                segment[segment <= 0] = np.nan
                yield str(ident), arm, measurements(segment, 5)
    finally:
        book.close()


def save_rows(folder, name, rows, train=False):
    ids, groups, readings = map(np.array, zip(*rows))
    if len(set(zip(ids, groups))) != len(ids):
        raise ValueError(f'Duplicate tracks in {name}')
    eligible = np.isfinite(readings[:, :3]).all(axis=1)
    index = training_subset(ids, groups, readings, 128) if train else np.flatnonzero(eligible)
    np.savez_compressed(folder / f'{name}_pilots.npz', ids=ids[index], groups=groups[index], x=readings[index, :3])
    np.savez_compressed(folder / f'{name}_outcomes.npz', ids=ids[index], groups=groups[index], y=readings[index, 3:])
    return {'births': len(ids), 'eligible_pilot': int(eligible.sum()), 'selected': len(index),
            'groups': {k: int((groups[index] == k).sum()) for k in np.unique(groups[index])}}


def prepare(archive, output):
    from lineage_clock import load
    from mammary_clock_external import sha
    from rb_independent_division import SOURCE_SHA

    cycle = archive / '2026-11-27-cycle-transfer'
    raw = cycle / 'raw'
    cornwell = archive / '2026-11-27-visible-division-transfer/raw/41586_2023_6274_MOESM16_ESM.xlsx'
    expected = load(cycle / 'expected/cycle_transfer_frozen.json.gz')['min_sha256']
    # The original archive's SHA256SUMS covers these inputs and the analysis outputs.
    indexed = {line.split(maxsplit=1)[1].strip().lstrip('./'): line.split()[0]
               for line in (cycle / 'SHA256SUMS').read_text().splitlines() if line.strip()}
    sources = {}
    for path in sorted([*(raw / 'min').glob('*.mat'), *(raw / 'arora').glob('*.csv'), cornwell]):
        digest = sha(path)
        authoritative = SOURCE_SHA if path == cornwell else indexed.get(str(path.relative_to(cycle)))
        if digest != authoritative or (path.name in expected and digest != expected[path.name]):
            raise ValueError(f'Unexpected archived bytes in {path.name}')
        sources[path.name] = digest
    output.mkdir(parents=True, exist_ok=True)
    counts = {'min': save_rows(output, 'min', min_rows(raw / 'min'), train=True)}
    for tissue in ('mammary', 'retinal'):
        counts[tissue] = save_rows(output, tissue, arora_rows(raw / 'arora', tissue == 'retinal'))
    counts['cornwell'] = save_rows(output, 'cornwell', cornwell_rows(cornwell))
    (output / 'source_receipt.json').write_text(json.dumps({'counts': counts, 'raw_sha256': sources}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.source_archive, args.output)
