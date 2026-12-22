"""Post-hoc source normalization check following a discrepancy in the registered reconstruction."""
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

from golan_lavi_rppa_replicates import (GENES, RAW_SHA, RAW_URL, REPLICATES, TIMES, WHEEL_SHA, WHEEL_URL,
                                        download, need, read_rows, sha)

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_SHA = '3329dc7828ac5468c2b57de8b0d41456ec68a8c4998840a941c0335adeb4104d'
SENSITIVITY_SHA = '07c2edd5fc9cae42ea532474bd8af347d529c966a7d18037182d84b72da96d56'


def check_normalization(rows, official, times):
    grouped = defaultdict(list)
    for _, minute, replicate, *signals in rows:
        for gene, value in zip(GENES, signals):
            need(math.isfinite(value) and value > 0, 'POSITIVE_REPLICATE_INTENSITY')
            grouped[gene, replicate, minute].append(value)
    reviewed = {}
    for gene in GENES:
        # The four baseline plates per experiment distinguish mean from median.
        t0 = [statistics.mean(grouped[gene, rep, 0]) for rep in REPLICATES]
        curves = [[0.0] + [math.log2(statistics.median(grouped[gene, rep, t]) / baseline) for t in times[1:]]
                  for rep, baseline in zip(REPLICATES, t0)]
        reconstructed = [statistics.median(point) for point in zip(*curves)]
        difference = [v - ref for v, ref in zip(reconstructed, official[gene]['observed_log2_fold'])]
        reviewed[gene] = {'t0_plate_mean_by_experiment': t0, 'experiment_log2_fold': curves,
                          'median_experiment_log2_fold': reconstructed,
                          'reconstruction_minus_published_log2': difference,
                          'max_abs_difference_log2': max(map(abs, difference))}
    return reviewed


def main():
    primary_bytes = (ROOT / 'results/golan_lavi_fos_myc_score.json').read_bytes()
    sensitivity_bytes = (ROOT / 'results/golan_lavi_fos_myc_replicates.json').read_bytes()
    need(sha(primary_bytes) == PRIMARY_SHA and sha(sensitivity_bytes) == SENSITIVITY_SHA, 'REGISTERED_SCORES')
    with tempfile.TemporaryDirectory(dir='/dev/shm') as folder:
        wheel = Path(folder) / 'xlrd-2.0.2-py2.py3-none-any.whl'
        wheel.write_bytes(download(WHEEL_URL, 150000, WHEEL_SHA))
        sys.path.insert(0, str(wheel))
        import xlrd
        rows = read_rows(download(RAW_URL, 115712, RAW_SHA), xlrd)
    official = json.loads(primary_bytes)['assays']['protein']
    checked = check_normalization(rows, official, TIMES)
    print(json.dumps({'status': 'post-hoc arithmetic reconciliation', 'source_sha256': RAW_SHA,
                      'primary_score_sha256': PRIMARY_SHA, 'registered_reconstruction_sha256': SENSITIVITY_SHA,
                      'scorer_sha256': sha(Path(__file__).read_bytes()), 'minutes': TIMES,
                      'genes': checked}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
