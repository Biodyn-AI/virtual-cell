"""Score frozen FOS and MYC RNA forecasts in the separate parental MCF10A study GSE6784."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import statistics

from golan_lavi_rppa_replicates import download
from score_dusp6_gse282654 import need, sha

MINUTES = [0, 20, 40, 60, 120, 240, 480]
SAMPLES = [f'GSM{i}' for i in range(156771, 156784)]
TITLES = ['Unstimulated MCF10A cells'] + [
    f'{minute} MIN {agent} STIMULATED MCF10A cells' for agent in ('EGF', 'SERUM') for minute in MINUTES[1:]]
GENES = {'FOS': ('209189_at', '2353', 'BC004490'), 'MYC': ('202431_s_at', '4609', 'NM_002467')}
GEO = 'https://ftp.ncbi.nlm.nih.gov/geo/'
MATRIX = (GEO + 'series/GSE6nnn/GSE6784/matrix/GSE6784_series_matrix.txt.gz', 627379,
          '8ec84ab4c0675fdb60fc1aab980bbc410653005b78ac53ac954bc084ea8100f0')
PLATFORM = (GEO + 'platforms/GPLnnn/GPL571/annot/GPL571.annot.gz', 4504226,
            '9f5a482f9f3d478b47fc80124600319e569f1e9ab447f3f256d61b1fbacce4fa')
FAMILY = (GEO + 'series/GSE6nnn/GSE6784/soft/GSE6784_family.soft.gz', 7620204,
          'd700bed1fe4aed7aedf5bc6c49565be203cd89723775a6f27505025d3862f43d')


def annotation(payload):
    """Audit every annotation matching the selected gene symbols or Entrez identifiers."""
    found = {}
    with gzip.open(io.BytesIO(payload), 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip() == '!platform_table_begin':
                break
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['ID'] == '!platform_table_end':
                break
            symbols = {s.strip() for s in row['Gene symbol'].split('///')}
            ids = {s.strip() for s in row['Gene ID'].split('///')}
            for gene, (probe, entrez, accession) in GENES.items():
                if gene in symbols or entrez in ids:
                    need(gene not in found and symbols == {gene} and ids == {entrez} and
                         row['ID'] == probe and row['GenBank Accession'] == accession, 'PROBE_MAPPING')
                    found[gene] = {'probe': probe, 'gene_id': entrez, 'source_accession': accession}
    need(found.keys() == GENES.keys(), 'PROBE_MAPPING')
    return found


def intensities(payload, selected=None):
    if selected is None:
        selected = {definition[0]: gene for gene, definition in GENES.items()}
    measured, metadata = {}, {}
    with gzip.open(io.BytesIO(payload), 'rt', encoding='utf-8') as stream:
        reader = csv.reader(stream, delimiter='\t')
        for row in reader:
            if row == ['!series_matrix_table_begin']:
                break
            if row and row[0] in ('!Sample_title', '!Sample_geo_accession', '!Sample_platform_id'):
                metadata[row[0]] = row[1:]
        need(metadata == {'!Sample_title': TITLES, '!Sample_geo_accession': SAMPLES,
                          '!Sample_platform_id': ['GPL571'] * 13}, 'ARRAY_METADATA')
        need(next(reader) == ['ID_REF', *SAMPLES], 'ARRAY_COLUMNS')
        for row in reader:
            if row == ['!series_matrix_table_end']:
                break
            if row[0] in selected:
                gene = selected[row[0]]
                need(gene not in measured, 'DUPLICATE_PROBE')
                need(len(row) == 14, 'ARRAY_ROW_WIDTH')
                values = [float(v) for v in row[1:8]]
                need(all(math.isfinite(v) and v > 0 for v in values), 'POSITIVE_MAS5_INTENSITY')
                measured[gene] = values
    need(set(measured) == set(selected.values()), 'MISSING_PROBE')
    return measured


def detection_calls(payload, measured, selected=None):
    if selected is None:
        selected = {definition[0]: gene for gene, definition in GENES.items()}
    calls = {target: {} for target in selected.values()}
    sample, table = None, False
    with gzip.open(io.BytesIO(payload), 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('^SAMPLE = '):
                sample = line.strip().split(' = ', 1)[1]
                table = False
            elif line.strip() == '!sample_table_begin' and sample in SAMPLES[:7]:
                need(next(stream).strip() == 'ID_REF\tVALUE\tABS_CALL', 'DETECTION_HEADER')
                table = True
            elif line.strip() == '!sample_table_end':
                table = False
            elif table:
                probe, signal, call = line.rstrip('\r\n').split('\t')
                if probe in selected:
                    gene = selected[probe]
                    need(sample not in calls[gene] and call in ('P', 'A', 'M', 'NC'), 'DETECTION_CALL')
                    need(float(signal) == measured[gene][SAMPLES.index(sample)], 'SIGNAL_MISMATCH')
                    calls[gene][sample] = call
    need(all(set(values) == set(SAMPLES[:7]) for values in calls.values()), 'MISSING_DETECTION_CALL')
    return {gene: [lookup[s] for s in SAMPLES[:7]] for gene, lookup in calls.items()}


def score_gene(values, model_folds):
    observed = [math.log2(v / values[0]) for v in values]
    projected = {name: [math.log2(v) for v in folds[1:]] for name, folds in model_folds.items()}
    projected.update(no_change=[0] * 6, persistence=observed[:-1])
    scores = {}
    for name, prediction in projected.items():
        errors = [p - actual for p, actual in zip(prediction, observed[1:])]
        absolute = [abs(v) for v in errors]
        scores[name] = {'predicted_poststim_log2_fold': prediction, 'signed_error_log2': errors,
                        'absolute_error_log2': absolute, 'mae_log2': statistics.mean(absolute)}
    for name in model_folds:
        for comparator in ('no_change', 'persistence'):
            scores[name][f'skill_vs_{comparator}_log2'] = scores[comparator]['mae_log2'] - scores[name]['mae_log2']
    return {'mas5_signal': values, 'observed_log2_fold': observed, 'scores': scores}


def evaluate(path, expected_sha):
    raw = path.read_bytes()
    need(sha(raw) == expected_sha, 'FORECAST_SHA')
    forecast = json.loads(raw)
    need(forecast.get('rna_minutes') == MINUTES and all(type(t) is int for t in forecast['rna_minutes']), 'GRID')
    models = forecast.get('models')
    need(isinstance(models, dict) and models and not {'no_change', 'persistence'} & models.keys(), 'MODELS')
    for panel in models.values():
        need(isinstance(panel, dict) and panel.keys() == GENES.keys(), 'GENES')
        for entry in panel.values():
            fold = entry.get('rna_fold') if isinstance(entry, dict) else None
            need(isinstance(fold, list) and len(fold) == len(MINUTES) and all(
                type(v) in (float, int) and math.isfinite(v) and v > 0 for v in fold) and fold[0] == 1, 'FOLD')
    identity = annotation(download(*PLATFORM))
    measured = intensities(download(*MATRIX))
    calls = detection_calls(download(*FAMILY), measured)
    genes = {gene: {**identity[gene], 'mas5_detection_call': calls[gene],
                    **score_gene(values, {name: panel[gene]['rna_fold'] for name, panel in models.items()})}
             for gene, values in measured.items()}
    return {'series': 'GSE6784', 'publication': 'https://doi.org/10.1038/ng1987',
            'sources': {k: {'url': artifact[0], 'bytes': artifact[1], 'sha256': artifact[2]}
                        for k, artifact in [('matrix', MATRIX), ('platform', PLATFORM), ('family', FAMILY)]},
            'forecast_file': path.name, 'forecast_sha256': expected_sha, 'scorer_sha256': sha(Path(__file__).read_bytes()),
            'samples': SAMPLES[:7], 'minutes': MINUTES, 'scored_minutes': MINUTES[1:], 'deprivation_h': 24,
            'egf_ng_ml': 20, 'genes': genes, 'limits': [
                'One deposited array per time. P, M, A and NC detection calls are retained without filtering.',
                'GPL571 has one probe set per registered gene. MYC uses an s_at probe set. Gene annotations '
                'support gene-level association and cannot resolve transcript isoforms or exclude cross-hybridization.',
                'Total RNA with MAS5 global scaling is compared to a lumped cytoplasmic model RNA fold.',
                'GSE6784 was previously catalogued as a DUSP6 source. Its FOS/MYC numeric outcomes were '
                'reserved. The Amit and Zeisel studies share investigators and have distinct GEO releases and platforms.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast', type=Path, required=True)
    parser.add_argument('--forecast-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.forecast, args.forecast_sha256), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
