"""Recheck the registered protein scores against the four biological experiments in mmc5.xls."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import urllib.request

from score_golan_lavi_pulses import GENES, MINUTES, WORKBOOK_SHA, need, sha

RAW_URL = 'https://ars.els-cdn.com/content/image/1-s2.0-S2211124717303315-mmc5.xls'
RAW_SHA = 'ddbe8411bccdd6e1e44aa8721a05c2edc8ff704f69618f4f9d11da32695e0f60'
WHEEL_URL = ('https://files.pythonhosted.org/packages/1a/62/c8d562e7766786ba6587d09c5a8ba9f718ed3fa8'
             'af7f4553e8f91c36f302/xlrd-2.0.2-py2.py3-none-any.whl')
WHEEL_SHA = 'ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9'
REPLICATES = range(1, 5)
TIMES = MINUTES['protein']


def summarize(rows):
    """Reduce plates within (experiment,time) before forming each experiment's own T0 fold."""
    seen = set()
    plate_groups = defaultdict(list)
    for name, minute, replicate, *values in rows:
        need(isinstance(name, str) and name not in seen and replicate in REPLICATES and
             name.endswith(f'rep{int(replicate)}') and minute in TIMES and len(values) == 2,
             'SAMPLE_IDENTITY')
        seen.add(name)
        for gene, value in zip(GENES, values):
            plate_groups[gene, int(replicate), int(minute)].append((name, value))
    summary = {}
    for gene in GENES:
        curves, counts, issues = {}, {}, []
        for replicate in REPLICATES:
            medians, counts[str(replicate)] = [], []
            for minute in TIMES:
                plates = plate_groups[gene, replicate, minute]
                counts[str(replicate)].append(len(plates))
                need(plates, 'ABSENT_EXPERIMENT_TIME')
                positive = []
                for name, value in plates:
                    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                        reason = ('nonpositive' if type(value) in (int, float) and value <= 0
                                  else 'missing_or_nonnumeric')
                        issues.append({'sample': name, 'minute': minute, 'replicate': replicate,
                                       'reason': reason})
                    else:
                        positive.append(value)
                # Keep a missing plate visible. Do not form the group median from a smaller set.
                medians.append(statistics.median(positive) if len(positive) == len(plates) else None)
            curves[str(replicate)] = [math.log2(v / medians[0]) if v and medians[0] else None
                                      for v in medians]
        reconstructed = [math.log2(statistics.median(2 ** v for v in point))
                         if all(v is not None for v in point) else None
                         for point in zip(*curves.values())]
        summary[gene] = {'replicate_log2_fold': curves, 'replicate_plate_counts': counts,
                         'reconstructed_log2_median_fold': reconstructed, 'issues': issues}
    return summary


def read_rows(payload, xlrd):
    book = xlrd.open_workbook(file_contents=payload, on_demand=True)
    sheet = book.sheet_by_name('new Figures1,2,4,S3')
    header = sheet.row_values(1)
    need(header[:3] == ['Sample name', 'Time of EGF (min)', 'Biological replicate']
         and all(header.count(gene) == 1 for gene in GENES), 'WORKSHEET_HEADER')
    selected = [0, 1, 2, *(header.index(gene) for gene in GENES)]
    return [tuple(sheet.cell_value(row, col) for col in selected) for row in range(2, sheet.nrows)]


def assess(summary, registered):
    for gene, evidence in summary.items():
        primary = registered['assays']['protein'][gene]
        observed = primary['observed_log2_fold']
        difference = [v - baseline if v is not None else None for v, baseline in
                      zip(evidence['reconstructed_log2_median_fold'], observed)]
        evidence['reconstruction_minus_published_log2'] = difference
        evidence['all_14_within_1e_minus_6'] = all(v is not None and abs(v) <= 1e-6 for v in difference)
        scores = {}
        for replicate, curve in evidence['replicate_log2_fold'].items():
            if any(v is None for v in curve):
                scores[replicate] = None
                continue
            scores[replicate] = {}
            for name, forecast_score in primary['scores'].items():
                predicted = curve[:-1] if name == 'persistence' else forecast_score['predicted_poststim_log2_fold']
                scores[replicate][name] = statistics.mean(abs(v - actual) for v, actual in zip(predicted, curve[1:]))
        evidence['per_experiment_mae_log2'] = scores
    return summary


def download(url, cap, digest):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}),
                                timeout=60) as response:
        payload = response.read(cap + 1)
    need(len(payload) <= cap and sha(payload) == digest, 'SOURCE_SHA')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', required=True, type=Path)
    parser.add_argument('--primary-sha256', required=True)
    args = parser.parse_args()
    primary_bytes = args.primary.read_bytes()
    need(sha(primary_bytes) == args.primary_sha256, 'PRIMARY_SHA')
    primary = json.loads(primary_bytes)
    need(primary['workbook_sha256'] == WORKBOOK_SHA and all(
        primary['assays']['protein'][gene]['minutes'] == TIMES for gene in GENES), 'PRIMARY_ASSAY')
    # xlrd reads legacy BIFF8. Load the release wheel only from Linux shared memory.
    # The original assay XLS bytes stay in process memory throughout.
    with tempfile.TemporaryDirectory(dir='/dev/shm') as directory:
        wheel = Path(directory) / 'xlrd-2.0.2-py2.py3-none-any.whl'
        wheel.write_bytes(download(WHEEL_URL, 150000, WHEEL_SHA))
        sys.path.insert(0, str(wheel))
        import xlrd
        plate_rows = read_rows(download(RAW_URL, 115712, RAW_SHA), xlrd)
    evidence = assess(summarize(plate_rows), primary)
    print(json.dumps({'source': RAW_URL, 'raw_sha256': RAW_SHA, 'xlrd_wheel_sha256': WHEEL_SHA,
                      'primary_score_sha256': args.primary_sha256, 'forecast_sha256': primary['forecast_sha256'],
                      'scorer_sha256': sha(Path(__file__).read_bytes()), 'minutes': TIMES,
                      'scored_minutes': TIMES[1:], 'biological_experiments': 4,
                      'samples_or_plates': len(plate_rows), 'genes': evidence}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
