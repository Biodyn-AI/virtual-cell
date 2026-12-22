"""Descriptive 24h DUSP6 EGF/PBS score; no fitting or data acquisition.

Use released estimated counts, not the unverified log2-TPM transformation.
Six-sample normalization lacks transcript-length offsets: this is not DESeq2
inference, absolute abundance, or a matched cytoplasmic mature-RNA measurement.
Before lock, use --metadata and synthetic tests only. The SHA-locked server CLI
consumes gzip stdin in RAM; the caller owns acquisition and publication.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys

SERIES = 'GSE282654'
COUNTS_URL = ('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE282nnn/GSE282654/suppl/'
              'GSE282654_MDD_ligandCombination_RNAseq_counts_allGene.csv.gz')
HEADER_SHA = '57c36b8b41f80ce00fb9987d4aa903794e52e876b89914df2281210b5685a211'
TARGET_ID = 'ENSG00000139318'
SAMPLES = [
    dict(GSM='GSM8648211', group='PBS', replicate=1, column='RNA200630LH_1_PBS_S2', BioSample='SAMN44996751', SRX='SRX26825184'),
    dict(GSM='GSM8648220', group='PBS', replicate=2, column='RNA200630LH_2_PBS_S11', BioSample='SAMN44996742', SRX='SRX26825193'),
    dict(GSM='GSM8648229', group='PBS', replicate=3, column='RNA200630LH_3_PBS_S20', BioSample='SAMN44996733', SRX='SRX26825202'),
    dict(GSM='GSM8648212', group='EGF', replicate=1, column='RNA200630LH_1_EGF_S3', BioSample='SAMN44996750', SRX='SRX26825185'),
    dict(GSM='GSM8648221', group='EGF', replicate=2, column='RNA200630LH_2_EGF_S12', BioSample='SAMN44996741', SRX='SRX26825194'),
    dict(GSM='GSM8648230', group='EGF', replicate=3, column='RNA200630LH_3_EGF_S21', BioSample='SAMN44996732', SRX='SRX26825203')]
SELECTED_COLUMNS = [row['column'] for row in SAMPLES]
# This order and physical header SHA were read without any gene rows.
HEADER = ['ensembl_gene_id', 'hgnc_symbol', 'gene_biotype'] + [
    f'RNA200630LH_{rep}_{condition}_S{offset+number}'
    for rep, offset in ((1, 0), (2, 9), (3, 18))
    for condition, number in (('CTRL', 1), ('EGF_OSM', 8), ('EGF', 3),
                              ('EGF_TGFB', 4), ('OSM', 5), ('OSM_TGFB_EGF', 9),
                              ('OSM_TGFB', 7), ('PBS', 2), ('TGFB', 6))]
MAX_COMPRESSED = 2 * 1024 * 1024
MAX_EXPANDED = 16 * 1024 * 1024
MAX_ROWS = 100000


def need(value, label):
    if not value:
        raise ValueError(label)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def analysis_contract():
    return dict(series=SERIES, endpoint_hours=24, target_ensembl_gene_id=TARGET_ID,
                target_hgnc_symbol='DUSP6', counts_URL=COUNTS_URL,
                header_sha256=HEADER_SHA, samples=SAMPLES,
                normalization='six_sample_exp_median_log_ratio_all_positive_genes',
                estimand='log2(arithmetic_mean_EGF_normalized_counts/arithmetic_mean_PBS_normalized_counts)',
                null_log2=0, skill='abs(observed)-abs(prediction-observed)',
                sensitivity='nine leave-one-per-group means with fixed six-sample factors; not CI',
                pseudocount=None, fitting=False, inference=False,
                length_offsets_available=False, other_21_sample_values_decoded=False,
                primary_methods='https://pmc.ncbi.nlm.nih.gov/articles/PMC12496203/',
                author_code_commit='496ab60a31386188d1b2890af53a92b973c5d783',
                related_reuse='Cell Systems 2026 PMC13134452 reuses this accession; not independent data')


def soft_fields(text):
    """Read GEO metadata only; a matrix/table section is outside this API."""
    need(type(text) is str, 'SOFT_TEXT')
    fields = {}
    for line in text.splitlines():
        need('_table_begin' not in line.lower(), 'EXPRESSION_TABLE_CLOSED')
        if line.startswith(('!', '^')) and ' = ' in line:
            key, value = line.split(' = ', 1)
            fields.setdefault(key, []).append(value)
    return fields


def verify_geo_metadata(series_text, sample_texts):
    """Validate fixed identities and condition membership before expression use."""
    s = soft_fields(series_text)
    need(s.get('^SERIES') == s.get('!Series_geo_accession') == [SERIES]
         and s.get('!Series_platform_id') == ['GPL16791']
         and s.get('!Series_pubmed_id') == ['41054517'], 'SERIES_IDENTITY')
    need(set(s.get('!Series_sample_id', [])) == {'GSM'+str(i) for i in range(8648210, 8648237)}
         and len(s['!Series_sample_id']) == 27, 'SERIES_SAMPLE_SET')
    need('24 hours' in ' '.join(s.get('!Series_overall_design', [])), 'ENDPOINT_24H')
    need(type(sample_texts) is dict and set(sample_texts) == {r['GSM'] for r in SAMPLES}, 'SIX_METADATA_SAMPLES')
    for row in SAMPLES:
        f = soft_fields(sample_texts[row['GSM']])
        treatment = 'PBS' if row['group'] == 'PBS' else '10ng/mL EGF'
        title = f"MCF10A_{row['group']}_Replicate{row['replicate']}"
        need(f.get('^SAMPLE') == f.get('!Sample_geo_accession') == [row['GSM']]
             and f.get('!Sample_title') == [title]
             and f.get('!Sample_source_name_ch1') == ['MCF10A']
             and f.get('!Sample_series_id') == [SERIES]
             and 'treatment: '+treatment in f.get('!Sample_characteristics_ch1', []), 'SAMPLE_GROUP_IDENTITY')
        need(f.get('!Sample_description') == ['Library name: Sample'+row['column'].rsplit('_S', 1)[1],
                                             row['column']], 'COLUMN_DESCRIPTION')
        relations = ' '.join(f.get('!Sample_relation', []))
        need(row['BioSample'] in relations and row['SRX'] in relations, 'BIOSAMPLE_SRX_IDENTITY')
        processing = ' '.join(f.get('!Sample_data_processing', []))
        need(all(word in processing for word in ('Kallisto', '0.46.2', 'GENCODE V24', 'tximport', '1.8.0', 'counts')), 'ESTIMATED_COUNT_METHOD')
    return dict(passed=True, series=SERIES, series_samples=27, selected_samples=6,
                biological_replication_source='Primary paper describes three biological replicates',
                observational_pairing_assumed=False)


def median_ratio_factors(count_rows):
    """Exp(median(log(count)-mean(log(count)))) with no zero replacement.

    This states the median-on-logs even-N convention explicitly. A gene with
    any zero is excluded from factor construction, but remains in the target
    summary if its group means are positive. Fractional estimates stay intact.
    """
    need(bool(count_rows), 'NORMALIZATION_GENES')
    width = len(count_rows[0])
    ratios = [[] for _ in range(width)]
    for row in count_rows:
        need(len(row) == width and all(math.isfinite(x) and x >= 0 for x in row), 'FINITE_NONNEGATIVE_COUNTS')
        if min(row) == 0:
            continue
        logs = [math.log(x) for x in row]
        mean = math.fsum(logs) / width
        for column, value in enumerate(logs):
            ratios[column].append(value-mean)
    need(width > 0 and all(ratios), 'NORMALIZATION_GENES')
    factors = [math.exp(statistics.median(values)) for values in ratios]
    need(all(math.isfinite(x) and x > 0 for x in factors), 'FINITE_SIZE_FACTORS')
    return factors


def score_csv(payload, prediction):
    """Pure RAM score. Actual payloads may be passed only after written lock."""
    need(type(prediction) in (float, int) and math.isfinite(prediction), 'FINITE_PREDICTION')
    need(type(payload) is bytes and 0 < len(payload) <= MAX_EXPANDED, 'CSV_CAP')
    first = payload.split(b'\n', 1)[0] + b'\n'
    need(sha(first) == HEADER_SHA, 'EXACT_HEADER_SHA')
    reader = csv.reader(io.StringIO(payload.decode('utf-8'), newline=''), strict=True)
    need(next(reader) == HEADER, 'EXACT_HEADER')
    selected = [HEADER.index(name) for name in SELECTED_COLUMNS]
    seen = set()
    counts = []
    target = None
    for row in reader:
        need(len(row) == len(HEADER) and len(counts) < MAX_ROWS, 'COMPLETE_CSV_ROW')
        gene, symbol = row[:2]
        need(gene and gene.strip() == gene and '\x00' not in gene, 'GENE_ID')
        # Retain PAR_Y identity; valid non-target GENCODE names are not filtered.
        base = re.sub(r'\.[0-9]+(?=_PAR_Y$|$)', '', gene)
        need(base not in seen, 'UNIQUE_GENE')
        seen.add(base)
        values = [float(row[i]) for i in selected]
        need(all(math.isfinite(x) and x >= 0 for x in values), 'FINITE_NONNEGATIVE_COUNTS')
        counts.append(values)
        if base == TARGET_ID or symbol == 'DUSP6':
            need(base == TARGET_ID and symbol == 'DUSP6' and target is None, 'DUSP6_IDENTITY')
            target = (gene, values)
    need(target is not None, 'DUSP6_MISSING')
    factors = median_ratio_factors(counts)
    normalized = [x/f for x, f in zip(target[1], factors)]
    means = [math.fsum(normalized[:3])/3, math.fsum(normalized[3:])/3]
    need(all(math.isfinite(x) and x > 0 for x in means), 'POSITIVE_GROUP_MEANS')
    omissions = []
    for i in range(3):
        for j in range(3):
            pbs = math.fsum(normalized[k] for k in range(3) if k != i)/2
            egf = math.fsum(normalized[3+k] for k in range(3) if k != j)/2
            value = math.log2(egf)-math.log2(pbs) if min(pbs, egf) > 0 else None
            omissions.append(dict(omitted_PBS_GSM=SAMPLES[i]['GSM'], omitted_EGF_GSM=SAMPLES[3+j]['GSM'],
                                  observed_log2_EGF_over_PBS=value))
    values = [row['observed_log2_EGF_over_PBS'] for row in omissions]
    complete = all(value is not None for value in values)
    bounds = dict(minimum=min(values), maximum=max(values)) if complete else None
    observed = math.log2(means[1])-math.log2(means[0])
    model_error = abs(float(prediction)-observed)
    null_error = abs(observed)
    return dict(schema='dusp6_gse282654_descriptive_score_v1', series=SERIES,
                target_ensembl_gene_id=target[0], biological_replicates_per_group=3,
                observed_log2_EGF_over_PBS=observed, prediction_log2_EGF_over_PBS=float(prediction),
                null_log2=0, model_absolute_error_log2=model_error, null_absolute_error_log2=null_error,
                absolute_error_skill_log2=null_error-model_error,
                relative_absolute_error_skill=None if null_error == 0 else 1-model_error/null_error,
                normalized_group_means=dict(zip(('PBS', 'EGF'), means)),
                normalized_DUSP6_samples=[dict(row, normalized_estimated_counts=value)
                                          for row, value in zip(SAMPLES, normalized)],
                leave_one_per_group=omissions, leave_one_per_group_factors_fixed=True,
                leave_one_per_group_complete=complete, leave_one_per_group_range_log2=bounds,
                size_factors=dict(zip(SELECTED_COLUMNS, factors)), gene_rows=len(counts),
                normalization_genes=sum(all(x > 0 for x in row) for row in counts),
                normalization=analysis_contract()['normalization'], pseudocount=None, p_value=None,
                fitted_parameters=0, input_uncompressed_sha256=sha(payload), raw_matrix_redistributed=False,
                scope='exploratory relative bulk poly(A) RNA; not per-cell or matched cytoplasmic mature RNA')


def unpack_counts(compressed, expanded_cap=MAX_EXPANDED):
    need(type(compressed) is bytes and len(compressed) <= MAX_COMPRESSED, 'COMPRESSED_CAP')
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        body = stream.read(expanded_cap+1)
        need(len(body) <= expanded_cap and stream.read(1) == b'', 'EXPANDED_CAP')
    return body


def validate_lock(body, expected_sha):
    need(type(body) is bytes and sha(body) == expected_sha, 'LOCK_SHA')
    def pairs(rows):
        answer = {}
        for key, value in rows:
            need(key not in answer, 'DUPLICATE_LOCK_KEY')
            answer[key] = value
        return answer
    lock = json.loads(body, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('NONFINITE_LOCK')))
    need(lock.get('schema') == 'dusp6_gse282654_lock_v1' and lock.get('status') == 'LOCKED'
         and lock.get('outcome_access_authorized') is True, 'WRITTEN_OUTCOME_LOCK')
    need(lock.get('analysis_contract') == analysis_contract(), 'LOCK_CONTRACT')
    prediction = lock.get('prediction_log2_EGF_over_PBS')
    need(type(prediction) in (float, int) and math.isfinite(prediction), 'FINITE_PREDICTION')
    return prediction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', action='store_true')
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--lock-sha')
    args = parser.parse_args(argv)
    if args.metadata:
        print(json.dumps(analysis_contract(), sort_keys=True))
        return 0
    need(args.lock is not None and args.lock_sha is not None, 'LOCK_ARGUMENTS')
    prediction = validate_lock(args.lock.read_bytes(), args.lock_sha)
    need(Path(__file__).resolve().parents[1] == Path('/home/ubuntu/virtual-human-cell'), 'SERVER_ONLY_OUTCOME_INPUT')
    compressed = sys.stdin.buffer.read(MAX_COMPRESSED+1)
    result = score_csv(unpack_counts(compressed), prediction)
    result.update(lock_sha256=args.lock_sha, input_compressed_sha256=sha(compressed))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
