"""Evaluate frozen six-point RNA forecasts on parental MCF10A in GSE69822.

--metadata requests only GEO sample records. Outcome evaluation requires a
file hash supplied before acquisition. All matrix bytes remain in RAM.
"""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import re
import statistics
import urllib.request

from score_dusp6_gse282654 import median_ratio_factors, need, sha, soft_fields

MINUTES = [0, 15, 40, 90, 180, 300]
TARGET_ID = 'ENSG00000139318'
COLUMNS = ('wt_2_0 wt_3b_0 wt_4_0 wt_2_15 wt_3_15 wt_4_15 '
           'wt_2_40 wt_3b_40 wt_4b_40 wt_2_90 wt_3_90 wt_4_90 '
           'wt_2_180 wt_3_180 wt_4_180 wt_2_300 wt_3_300 wt_4_300').split()
GEO_URL = 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE69822&targ=gsm&form=text&view=brief'
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE69nnn/GSE69822/suppl/GSE69822_RNA-Seq_'
FILES = {'counts': ('Raw_Counts.txt.gz', 2907640), 'rpkm': ('RPKMs.txt.gz', 6241743)}
COUNT_HEADER_SHA = '5fc4ae5bc2351da4272ffe225bb81d945734e2cfb18bc045a856d23bcd6f9b23'
RPKM_HEADER_SHA = 'b2f40a710c9bc7571a5167c80c510a06a371e9fb24b731e5bd98194dd161fb2c'


def fetch(url, cap):
    with urllib.request.urlopen(url, timeout=90) as response:
        body = response.read(cap + 1)
    need(0 < len(body) <= cap, 'DOWNLOAD_SIZE')
    return body


def cohort_metadata(body):
    lines = body.decode().split('^SAMPLE = ')
    need(len(lines) == 76 and not lines[0].strip(), '75_GEO_SAMPLES')
    selected = []
    for record in lines[1:]:
        fields = soft_fields('^SAMPLE = ' + record)
        gsm = fields['^SAMPLE'][0]
        characteristics = fields['!Sample_characteristics_ch1']
        if not ('genotype: WT' in characteristics and
                any(x in characteristics for x in ['condition: no EGF + DMSO', 'condition: EGF Stimulation + DMSO'])):
            continue
        index = int(gsm.removeprefix('GSM')) - 1709515
        need(0 <= index < 18, 'WT_GSM_RANGE')
        minute, replicate = MINUTES[index // 3], index % 3 + 1
        expected_treatment = 'EGF Stimulation' if minute else 'no EGF'
        expected_time = f'{minute} min' if minute else '0'
        need(fields['!Sample_title'] == [f'MCF10a WT_t={minute}_replicate{replicate}']
             and fields['!Sample_geo_accession'] == [gsm]
             and fields['!Sample_series_id'] == ['GSE69822']
             and fields['!Sample_organism_ch1'] == ['Homo sapiens']
             and fields['!Sample_molecule_ch1'] == ['total RNA']
             and fields['!Sample_platform_id'] == ['GPL16791']
             and {'cell line: MCF10a', 'condition: ' + expected_treatment + ' + DMSO',
                  'timepoint: ' + expected_time}.issubset(characteristics), 'WT_SAMPLE_IDENTITY')
        need(all(term in ' '.join(fields['!Sample_data_processing']) for term in
                 ['HTSeq v0.6.1', 'human GRCh37', 'TopHat v2.0.10']), 'COUNT_PROCESSING')
        need('EGF (10ng/ml)' in ' '.join(fields['!Sample_description']), 'EGF_DOSE')
        selected.append({'gsm': gsm, 'minute': minute, 'geo_replicate_label': replicate})
    need(sorted(x['gsm'] for x in selected) == [f'GSM{i}' for i in range(1709515, 1709533)], '18_WT_SAMPLES')
    return {'url': GEO_URL, 'sha256': sha(body), 'samples': selected,
            'paper': 'https://doi.org/10.1093/nar/gkv1015',
            'replication': 'Figure 2 labels technical triplicates; no biological inference',
            'count_column_match': 'group/time membership; no individual GSM-to-column pairing assumed'}


def own_baseline(values):
    need(len(values) == len(MINUTES) and all(math.isfinite(v) and v > 0 for v in values), 'POSITIVE_TIME_MEANS')
    return [v / values[0] for v in values]


def count_summary(payload, expected_header_sha=COUNT_HEADER_SHA):
    need(sha(payload.split(b'\n', 1)[0] + b'\n') == expected_header_sha, 'COUNT_HEADER_SHA')
    reader = csv.reader(io.TextIOWrapper(io.BytesIO(payload), encoding='utf-8', newline=''), strict=True)
    header = next(reader)
    need(header[0] == 'Gene_ID' and len(set(header)) == len(header)
         and [c for c in header if c.startswith('wt_')] == COLUMNS, 'WT_COLUMN_SET')
    columns = [header.index(label) for label in COLUMNS]
    seen, rows, excluded = set(), [], 0
    target = None
    for line in reader:
        need(len(line) == len(header), 'COUNT_ROW_WIDTH')
        gene = re.fullmatch(r'(ENSG[0-9]{11})(?:\.[0-9]+)?', line[0])
        if gene is None:
            excluded += 1
            continue
        gene_id = gene.group(1)
        need(gene_id not in seen, 'DUPLICATE_ENSEMBL_ID')
        seen.add(gene_id)
        raw = [line[c] for c in columns]
        need(all(v.isascii() and v.isdecimal() for v in raw), 'UNSIGNED_INTEGER_COUNTS')
        values = list(map(int, raw))
        rows.append(values)
        if gene_id == TARGET_ID:
            target = values
    need(target is not None, 'DUSP6_NOT_FOUND')
    factors = median_ratio_factors(rows)
    normalized = [n / f for n, f in zip(target, factors, strict=True)]
    means = [statistics.mean(normalized[start:start + 3]) for start in range(0, 18, 3)]
    return {'library_columns': COLUMNS, 'size_factors': factors, 'target_counts': target,
            'target_normalized_counts': normalized, 'mean_normalized_count': means,
            'fold': own_baseline(means), 'ensembl_genes': len(rows),
            'factor_genes': sum(min(row) > 0 for row in rows), 'excluded_non_ensembl_rows': excluded}


def rpkm_summary(payload):
    stream = io.BytesIO(payload)
    need(sha(stream.readline()) == RPKM_HEADER_SHA, 'RPKM_HEADER_SHA')
    times = {}
    for row in stream:
        columns = row.split()
        if len(columns) < 3 or columns[2] != b'WT':
            continue
        gene, symbol = columns[0].split(b'.', 1)[0], columns[1]
        if gene != TARGET_ID.encode() and symbol != b'DUSP6':
            continue
        need(gene == TARGET_ID.encode() and symbol == b'DUSP6' and len(columns) == 6, 'TARGET_MAPPING')
        minute, value, sd = int(columns[3]), float(columns[4]), float(columns[5])
        need(minute in MINUTES and minute not in times, 'UNIQUE_WT_TIME')
        need(math.isfinite(sd) and sd >= 0, 'RPKM_SD')
        times[minute] = (value, sd)
    need(set(times) == set(MINUTES), 'WT_TIMES')
    values = [times[t][0] for t in MINUTES]
    return {'mean_RPKM': values, 'published_SD': [times[t][1] for t in MINUTES], 'fold': own_baseline(values)}


def forecasts(contract):
    need(contract.get('minutes') == MINUTES and all(type(t) is int for t in contract['minutes']), 'FROZEN_TIMES')
    projected = {}
    for key in ['native_fold', 'revised_fold', 'closed_loop_fold']:
        if key == 'closed_loop_fold' and key not in contract:
            continue
        values = contract.get(key)
        need(type(values) is list and len(values) == len(MINUTES) and
             all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values)
             and values[0] == 1, 'FINITE_OWN_T0_FORECAST')
        projected[key] = values
    return projected


def score_folds(observed, projected):
    """Equal-time absolute log2-fold error, excluding the common T0 anchor."""
    need(own_baseline(observed) == observed, 'NORMALIZED_OBSERVATION')
    predicted = {**forecasts({'minutes': MINUTES, **projected}), 'no_change': [1] * len(MINUTES),
                 'persistence': [1, *observed[:-1]]}
    scores = {}
    for name, values in predicted.items():
        errors = [abs(math.log2(y) - math.log2(p))
                  for y, p in zip(observed[1:], values[1:], strict=True)]
        scores[name] = {'predicted_fold': values, 'absolute_error_log2': errors, 'mae_log2': statistics.mean(errors)}
    for row in scores.values():
        for key in ['native_fold', 'no_change', 'persistence']:
            row['skill_vs_' + key + '_log2'] = scores[key]['mae_log2'] - row['mae_log2']
    return scores


def evaluate(path, expected_sha):
    raw = path.read_bytes()
    need(sha(raw) == expected_sha, 'FORECAST_SHA')
    projected = forecasts(json.loads(raw))
    metadata = cohort_metadata(fetch(GEO_URL, 512 * 1024))
    report = {'series': 'GSE69822', 'target': TARGET_ID, 'symbol': 'DUSP6', 'minutes': MINUTES,
              'forecast_file': path.name, 'forecast_sha256': expected_sha, 'scorer_sha256': sha(Path(__file__).read_bytes()),
              'normalizer_sha256': sha(Path(__file__).with_name('score_dusp6_gse282654.py').read_bytes()),
              'metadata': metadata, 'assays': {}}
    for name, (filename, size) in FILES.items():
        url = BASE + filename
        blob = fetch(url, size)
        need(len(blob) == size, 'RELEASE_BYTE_COUNT')
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as archived:
            payload = archived.read(96 * 1024**2 + 1)
        need(len(payload) <= 96 * 1024**2, 'EXPANDED_SIZE')
        summary = count_summary(payload) if name == 'counts' else rpkm_summary(payload)
        report['assays'][name] = {'url': url, 'compressed_sha256': sha(blob), 'compressed_bytes': len(blob),
                                  'expanded_bytes': len(payload), **summary,
                                  'scores': score_folds(summary['fold'], projected)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--metadata', action='store_true')
    group.add_argument('--forecast', type=Path)
    parser.add_argument('--forecast-sha256')
    args = parser.parse_args()
    if args.metadata:
        report = cohort_metadata(fetch(GEO_URL, 512 * 1024))
    else:
        need(args.forecast_sha256 is not None, 'FORECAST_SHA_REQUIRED')
        report = evaluate(args.forecast, args.forecast_sha256)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
