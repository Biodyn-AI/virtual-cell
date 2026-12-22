"""Post-primary T0-labelled endpoint diagnostic; no fit or raw persistence.

T0 harvest relative to deprivation is not established by the available GEO
metadata or primary methods. Report labelled-group contrasts, not a verified
starvation trajectory, sustained time course, or absolute per-cell measurement.
"""
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SCORER = 'scripts/score_dusp6_gse282654.py'
SCORER_SHA = '14fe31ed40c275cce59dfe2b2334d6fd4348a28cebcdac225ccbc75afc1c0b0b'
GZIP_SHA = '6a50e3f9decd4ad292058b71e17f6735d473aa13a1af731518237e751cda384b'
PREDICTION_SHA = '5039252a85881bd45917f2e7aa81664eeabd718aaa0063ed48c44e45d9d05380'
PRIMARY_SHA = '65d9a33fcc625f68c3842d01245b31cf90e0f20fdac1b10934c8a5a4d2cc8a1f'
SELF = 'scripts/diagnose_dusp6_gse282654_t0.py'
TEST = 'tests/test_diagnose_dusp6_gse282654_t0.py'
OUTPUT = 'results/gse282654_dusp6_t0.json'
T0 = [dict(GSM=gsm, group='T0', replicate=i, column=f'RNA200630LH_{i}_CTRL_S{n}')
      for i, gsm, n in ((1, 'GSM8648210', 1), (2, 'GSM8648219', 10), (3, 'GSM8648228', 19))]
COLUMNS = [r['column'] for r in T0] + [
    'RNA200630LH_1_PBS_S2', 'RNA200630LH_2_PBS_S11', 'RNA200630LH_3_PBS_S20',
    'RNA200630LH_1_EGF_S3', 'RNA200630LH_2_EGF_S12', 'RNA200630LH_3_EGF_S21']


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def verify_t0(texts, scorer):
    need(set(texts) == {r['GSM'] for r in T0}, 'T0_METADATA_SET')
    for row in T0:
        f = scorer.soft_fields(texts[row['GSM']])
        need(f.get('^SAMPLE') == f.get('!Sample_geo_accession') == [row['GSM']]
             and f.get('!Sample_series_id') == ['GSE282654']
             and f.get('!Sample_title') == [f"MCF10A_T0Ctrl_Replicate{row['replicate']}"]
             and 'treatment: Null' in f.get('!Sample_characteristics_ch1', [])
             and f.get('!Sample_description') == [
                 'Library name: Sample'+row['column'].rsplit('_S', 1)[1], row['column']], 'T0_METADATA')
        processing = ' '.join(f.get('!Sample_data_processing', []))
        need(all(s in processing for s in ('Kallisto', '0.46.2', 'GENCODE V24', 'tximport', '1.8.0', 'counts')), 'T0_PROCESSING')
    return dict(columns_verified=True, processing_verified=True,
                harvest_relative_to_deprivation_verified=False,
                timing='T0Ctrl/Null labels; generic protocol describes 18h deprivation before ligands, not explicit T0 RNA harvest')


def diagnose(body, scorer, model_within):
    need(sha(body.split(b'\n', 1)[0]+b'\n') == scorer.HEADER_SHA, 'HEADER')
    reader = csv.reader(io.StringIO(body.decode(), newline=''), strict=True)
    need(next(reader) == scorer.HEADER, 'HEADER')
    indices = [scorer.HEADER.index(c) for c in COLUMNS]
    rows = []; seen = set(); target = None
    for row in reader:
        need(len(row) == len(scorer.HEADER) and len(rows) < scorer.MAX_ROWS, 'CSV_ROW')
        gene, symbol = row[:2]; base = re.sub(r'\.[0-9]+(?=_PAR_Y$|$)', '', gene)
        need(gene and base not in seen, 'UNIQUE_GENE'); seen.add(base)
        values = [float(row[i]) for i in indices]
        need(all(math.isfinite(v) and v >= 0 for v in values), 'COUNTS')
        rows.append(values)
        if base == scorer.TARGET_ID or symbol == 'DUSP6':
            need(base == scorer.TARGET_ID and symbol == 'DUSP6' and target is None, 'DUSP6_UNIQUE_IDENTITY')
            target = values
    need(target is not None, 'DUSP6_MISSING')
    factors = scorer.median_ratio_factors(rows)
    values = [v/f for v, f in zip(target, factors)]
    means = {group: math.fsum(values[i:i+3])/3 for group, i in (('T0', 0), ('PBS', 3), ('EGF', 6))}
    need(all(math.isfinite(v) and v > 0 for v in means.values()), 'POSITIVE_GROUP_MEANS')
    contrasts = {}
    for numerator, denominator in (('EGF', 'T0'), ('PBS', 'T0'), ('EGF', 'PBS')):
        prediction = model_within[numerator]/(1 if denominator == 'T0' else model_within[denominator])
        observed = math.log2(means[numerator])-math.log2(means[denominator])
        contrasts[numerator+'_over_'+denominator] = dict(observed_log2=observed,
            observed_fold=means[numerator]/means[denominator], model_fold=prediction,
            model_log2=math.log2(prediction), absolute_error_log2=abs(observed-math.log2(prediction)))
    six = scorer.score_csv(body, 0.)['observed_log2_EGF_over_PBS']
    return dict(posthoc=True, normalization='nine_sample_exp_median_log_ratio_all_positive_genes',
        gene_rows=len(rows), normalization_genes=sum(all(v > 0 for v in row) for row in rows),
        normalized_group_means=means, contrasts=contrasts,
        normalized_DUSP6_samples=dict(zip(COLUMNS, values)), six_sample_EGF_over_PBS_log2=six,
        six_vs_nine_EGF_over_PBS_log2_difference=contrasts['EGF_over_PBS']['observed_log2']-six,
        parameter_fit=False, pseudocount=None, absolute_abundance_claimed=False,
        sustained_time_course_claimed=False, primary_score_modified=False)


def bounded_get(url, cap):
    with urllib.request.urlopen(url, timeout=20) as response:
        need(response.status == 200, 'HTTP_STATUS')
        body = response.read(cap+1)
    need(len(body) <= cap, 'HTTP_CAP')
    return body


def main():
    need(sys.argv[1:] == ['--run'] and ROOT == Path('/home/ubuntu/virtual-human-cell'), 'EXPLICIT_SERVER_RUN')
    out = ROOT/OUTPUT; need(not out.exists(), 'FRESH_RESULT')
    need(sum((ROOT/n).stat().st_size for n in (SELF, TEST))+2580 < 14336, 'FORECAST_CAP')
    code = (ROOT/SCORER).read_bytes(); need(sha(code) == SCORER_SHA, 'SCORER_SHA')
    spec = importlib.util.spec_from_file_location('frozen_primary_scorer', ROOT/SCORER)
    scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
    def public(name, digest):
        body = (ROOT/name).read_bytes(); need(sha(body) == digest, 'PUBLIC_SHA'); return json.loads(body)
    primary = public('results/gse282654_dusp6_score.json', PRIMARY_SHA)
    prediction = public('results/gse282654_dusp6_prediction.json', PREDICTION_SHA)
    need(prediction['passed'] is True and primary['input_compressed_sha256'] == GZIP_SHA, 'QUALIFIED_PRIMARY')
    model = {}
    for group, dose in (('PBS', 0.), ('EGF', 1.56)):
        matches = [r for r in prediction['cases'] if r['precision'] == 'tight' and r['dose_nM'] == dose]
        need(len(matches) == 1, 'MODEL_CASE')
        values = matches[0]['m_DUSP6_nM']; model[group] = values[1]/values[0]
    texts = {}
    for row in T0:
        url = 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+row['GSM']+'&targ=self&form=text&view=full'
        texts[row['GSM']] = bounded_get(url, 200000).decode()
    metadata = verify_t0(texts, scorer)
    compressed = bounded_get(scorer.COUNTS_URL, scorer.MAX_COMPRESSED)
    need(sha(compressed) == GZIP_SHA, 'KNOWN_GZIP_SHA')
    body = scorer.unpack_counts(compressed)
    need(sha(body) == primary['input_uncompressed_sha256'], 'KNOWN_CSV_SHA')
    result = diagnose(body, scorer, model)
    need(result['six_sample_EGF_over_PBS_log2'] == primary['observed_log2_EGF_over_PBS'], 'SIX_SAMPLE_REPRODUCTION')
    result.update(schema='dusp6_gse282654_posthoc_t0_v1', t0_metadata=metadata,
        T0_metadata_sha256={k:sha(v.encode()) for k, v in texts.items()}, input_gzip_sha256=GZIP_SHA,
        prediction_sha256=PREDICTION_SHA, primary_score_sha256=PRIMARY_SHA,
        methods_URL='https://pmc.ncbi.nlm.nih.gov/articles/PMC12496203/',
        units='relative normalized estimated bulk poly(A) RNA counts', raw_persisted=False)
    need(sha((ROOT/SCORER).read_bytes()) == SCORER_SHA, 'SCORER_UNCHANGED')
    encoded = (json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    need(len(encoded) <= 2580 and sum((ROOT/n).stat().st_size for n in (SELF, TEST))+len(encoded) < 14336, 'COMPLETE_RESULT_CAP')
    with out.open('xb') as stream:
        need(stream.write(encoded) == len(encoded), 'COMPLETE_WRITE')
    print(encoded.decode(), end='')


if __name__ == '__main__':
    main()
