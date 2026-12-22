"""Freeze and score downstream cyclin and JUN RNA transfer in the EGF branch of GSE6784."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import statistics
import sys

from score_gse6784_pulses import (FAMILY, MATRIX, MINUTES, PLATFORM, SAMPLES, detection_calls,
                                  download, intensities, need, score_gene, sha)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vhcell.ieg_variants import VARIANTS

PROBES = {'CCND1': ['208711_s_at', '208712_at'],
          'CCND2': ['200951_s_at', '200952_s_at', '200953_s_at'],
          'CCND3': ['201700_at'],
          'JUN': ['201464_x_at', '201465_s_at', '201466_s_at', '213281_at']}
ENTREZ = {'CCND1': '595', 'CCND2': '894', 'CCND3': '896', 'JUN': '3725'}
REFERENCE_SHA = '1cab3262c9a73b2c21c4bdccf265aa3e5b1ec40e91e854d3f3f5cff269deca41'


def primary_probes(gene):
    # Plain _at probes take priority over shared-sequence _s_at. Keep x_at as sensitivity only.
    probes = PROBES[gene]
    return [p for p in probes if p.split('_', 1)[1] == 'at'] or [p for p in probes if p.endswith('_s_at')]


def median_probe_fold(measured, probes):
    log_curves = [[math.log2(v / measured[p][0]) for v in measured[p]] for p in probes]
    return [2 ** statistics.median(point) for point in zip(*log_curves)]


def annotation_rows(payload):
    matches = {gene: {} for gene in PROBES}
    with gzip.open(io.BytesIO(payload), 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip() == '!platform_table_begin':
                break
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['ID'] == '!platform_table_end':
                break
            symbols = {s.strip() for s in row['Gene symbol'].split('///')}
            entrez = {s.strip() for s in row['Gene ID'].split('///')}
            for gene, expected_id in ENTREZ.items():
                if gene in symbols or expected_id in entrez:
                    need(symbols == {gene} and entrez == {expected_id} and
                         row['ID'] not in matches[gene], 'TARGET_MAPPING')
                    matches[gene][row['ID']] = {'symbol': gene, 'entrez': expected_id,
                                                 'genbank_accession': row['GenBank Accession'] or None}
    need(all(set(matches[g]) == set(PROBES[g]) for g in PROBES), 'PROBE_SET')
    return matches


def summarize_forecasts(parts, reference):
    need(len(parts) == len(VARIANTS) and {p['variant'] for p in parts} == set(VARIANTS), 'VARIANTS')
    forecast = {'series': 'GSE6784', 'deprivation_hours': 24, 'bolus_nM': 3.12, 'rna_minutes': MINUTES,
                'parent_amit_forecast_sha256': REFERENCE_SHA, 'models': {}, 'solver': {}}
    for part in parts:
        arm = part['variant']
        cohort = part['cohorts']['amit_rna']
        need(cohort['minutes'] == MINUTES and cohort['hours_without_added_ligand'] == 24
             and part['bolus_EGF_nM'] == 3.12, 'FORECAST_CONTEXT')
        readout = cohort['readings']
        for gene in ('FOS', 'MYC'):
            need(readout[gene]['own_initial_fold'] == reference[arm][gene]['rna_fold'], 'UPSTREAM_REPLAY')
        panel = {g: {'rna_fold': readout[g]['own_initial_fold']} for g in PROBES}
        need(all(isinstance(r['rna_fold'], list) and len(r['rna_fold']) == len(MINUTES)
                 and r['rna_fold'][0] == 1 and all(type(v) in (float, int) and math.isfinite(v)
                 and v > 0 for v in r['rna_fold']) for r in panel.values()), 'DOWNSTREAM_FOLDS')
        forecast['models'][arm] = panel
        forecast['solver'][arm] = {'sbml_sha256': part['sbml_sha256'], 'source_sha256': part['source_sha256'],
                                   'dusp6_fit_sha256': part['dusp6_fit_sha256'],
                                   'preparation_scaled_error': part['preparation_scaled_error'],
                                   'all_state_scaled_error': cohort['all_state_scaled_error']}
    return forecast


def evaluate(path, digest):
    body = path.read_bytes()
    need(sha(body) == digest, 'FORECAST_SHA')
    frozen = json.loads(body)
    need(frozen['rna_minutes'] == MINUTES and frozen['deprivation_hours'] == 24 and frozen['bolus_nM'] == 3.12
         and frozen['parent_amit_forecast_sha256'] == REFERENCE_SHA and set(frozen['models']) == set(VARIANTS),
         'FORECAST_CONTEXT')
    for panel in frozen['models'].values():
        need(set(panel) == set(PROBES) and all(len(row['rna_fold']) == len(MINUTES) and row['rna_fold'][0] == 1
             and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in row['rna_fold'])
             for row in panel.values()), 'COMPLETE_PANEL')
    identity = annotation_rows(download(*PLATFORM))
    selected = {p: p for probes in PROBES.values() for p in probes}
    signal = intensities(download(*MATRIX), selected)
    flags = detection_calls(download(*FAMILY), signal, selected)
    genes = {}
    for gene, probes in PROBES.items():
        forecasts = {arm: panel[gene]['rna_fold'] for arm, panel in frozen['models'].items()}
        primary = primary_probes(gene)
        summary = score_gene(median_probe_fold(signal, primary), forecasts)
        genes[gene] = {'primary_probes': primary, 'sensitivity_only': [p for p in probes if p not in primary],
                       'observed_log2_fold': summary['observed_log2_fold'], 'scores': summary['scores'],
                       'probes': {p: {**identity[gene][p], 'detection': flags[p],
                                      **score_gene(signal[p], forecasts)} for p in probes}}
    return {'series': 'GSE6784', 'samples': SAMPLES[:7], 'minutes': MINUTES, 'forecast_sha256': digest,
            'scorer_sha256': sha(Path(__file__).read_bytes()),
            'reader_sha256': sha(Path(__file__).with_name('score_gse6784_pulses.py').read_bytes()),
            'sources': {name: {'url': asset[0], 'bytes': asset[1], 'sha256': asset[2]}
                        for name, asset in [('GPL571', PLATFORM), ('matrix', MATRIX), ('family', FAMILY)]},
            'genes': genes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=[*VARIANTS, 'assemble', 'score'])
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--forecast-sha256')
    args = parser.parse_args()
    def path(name):
        return args.directory / f'gse6784_downstream_{name}.json'
    if args.action in VARIANTS:
        from forecast_ieg_pulses import COHORTS, predict
        output = predict(args.action, rna_symbols=','.join([*PROBES, 'FOS', 'MYC']),
                         cohorts={'amit_rna': COHORTS['amit_rna']})
    elif args.action == 'assemble':
        reference = (ROOT / 'results/ieg_pulse_amit_forecast.json').read_bytes()
        need(sha(reference) == REFERENCE_SHA, 'REGISTERED_REFERENCE')
        parts = [json.loads(path(arm).read_bytes()) for arm in VARIANTS]
        output = summarize_forecasts(parts, json.loads(reference)['models'])
    else:
        output = evaluate(path('assemble'), args.forecast_sha256)
    with path(args.action).open('x') as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
