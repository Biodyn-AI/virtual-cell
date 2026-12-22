"""Score frozen FOS/MYC forecasts against Figure 2 of Golan-Lavi et al. (2017)."""
import argparse
import io
import json
import math
from pathlib import Path
import statistics
import urllib.request
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from score_dusp6_gse282654 import need, sha

URL = 'https://ars.els-cdn.com/content/image/1-s2.0-S2211124717303315-mmc3.xlsx'
WORKBOOK_SHA = '29fd74df9ca56ee1719fc8c65edc393b134868f2df296a5b78126d78894d6f55'
GENES = ('FOS', 'MYC')
MINUTES = {'rna': [0, 20, 40, 60, 120, 240, 480],
           'protein': [0, 20, 40, 60, 120, 240, 360, 480, 720, 960, 1200, 1440, 1800, 2880]}
# Worksheet names, log-fold units, gene-label and chronological value columns.
ASSAYS = {
    'rna': ('mRNA', 'Exon array log2 median of mRNA fold change', 'B', 'CDEFGHI'),
    'protein': ('Protein', 'RPPA log2 median of protein fold change', 'A', 'BCDEFGHIJKLMNO'),
}


def forecasts(document):
    models = document.get('models')
    need(isinstance(models, dict) and models and not {'no_change', 'persistence'} & models.keys(),
         'MODEL_NAMES')
    for assay, times in MINUTES.items():
        grid = document.get(assay + '_minutes')
        need(grid == times and all(type(minute) is int for minute in grid), 'TIME_GRID')
        for genes in models.values():
            need(isinstance(genes, dict) and set(genes) == set(GENES), 'GENE_SET')
            for gene in GENES:
                fold = genes[gene].get(assay + '_fold') if isinstance(genes[gene], dict) else None
                need(isinstance(fold, list) and len(fold) == len(times) and
                     all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in fold)
                     and fold[0] == 1, 'POSITIVE_OWN_T0_FORECAST')
    return models


def observations(payload):
    """Read only the two registered gene rows after checking workbook relationships and labels."""
    extracted = {}
    with ZipFile(io.BytesIO(payload)) as archive:
        sheets = ET.fromstring(archive.read('xl/workbook.xml')).findall('.//{*}sheet')
        relationships = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        strings = [''.join(node.text or '' for node in entry.iterfind('.//{*}t'))
                   for entry in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        for assay, (name, units, label_col, value_cols) in ASSAYS.items():
            sheet, = [s for s in sheets if s.get('name') == name]
            rid = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            part, = [r.get('Target') for r in relationships if r.get('Id') == rid]
            cells = {c.attrib['r']: c for c in ET.fromstring(archive.read('xl/' + part)).iterfind('.//{*}c')}

            def label(address):
                cell = cells[address]
                need(cell.get('t') == 's', 'EXPECTED_LABEL')
                return strings[int(cell.findtext('{*}v'))]

            def number(address):
                cell = cells[address]
                need(cell.get('t', 'n') == 'n', 'EXPECTED_NUMERIC')
                value = float(cell.findtext('{*}v'))
                need(math.isfinite(value), 'FINITE_LOG2_VALUE')
                return value

            need(label(label_col + '2') == units and label(label_col + '3') == 'Time (min)', 'ASSAY_UNITS')
            need([number(col + '3') for col in value_cols] == MINUTES[assay], 'DEPOSITED_GRID')
            extracted[assay] = {}
            for gene, row in zip(GENES, ('4', '10')):
                need(label(label_col + row) == gene, 'GENE_IDENTITY')
                extracted[assay][gene] = [number(col + row) for col in value_cols]
    return extracted


def compare(published, document):
    models = forecasts(document)
    report = {}
    for assay, times in MINUTES.items():
        report[assay] = {}
        for gene in GENES:
            deposited = published[assay][gene]
            # Inputs from the publisher already use log2. Subtract T0 on that scale.
            observed = [value - deposited[0] for value in deposited]
            expected = {'no_change': [0.0] * (len(times) - 1), 'persistence': observed[:-1]}
            for name, genes in models.items():
                expected[name] = [math.log2(v) for v in genes[gene][assay + '_fold'][1:]]
            scores = {}
            for name, prediction in expected.items():
                signed = [value - target for value, target in zip(prediction, observed[1:])]
                absolute = [abs(error) for error in signed]
                scores[name] = {'predicted_poststim_log2_fold': prediction, 'signed_error_log2': signed,
                                'absolute_error_log2': absolute, 'mae_log2': statistics.mean(absolute)}
            for name in models:
                mae = scores[name]['mae_log2']
                for comparator in ('no_change', 'persistence'):
                    scores[name][f'skill_vs_{comparator}_log2'] = scores[comparator]['mae_log2'] - mae
            report[assay][gene] = {'minutes': times, 'scored_minutes': times[1:],
                                   'deposited_log2_fold': deposited, 'observed_log2_fold': observed,
                                   'scores': scores}
    return report


def fetch():
    request = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read(23293)


def evaluate(path, forecast_sha):
    frozen = path.read_bytes()
    need(sha(frozen) == forecast_sha, 'FORECAST_SHA')
    document = json.loads(frozen)
    forecasts(document)  # Reject an incomplete or incompatible forecast before acquisition.
    payload = fetch()
    need(len(payload) == 23292 and sha(payload) == WORKBOOK_SHA, 'WORKBOOK_SHA')
    return {'source': URL, 'workbook_sha256': WORKBOOK_SHA, 'workbook_bytes': len(payload),
            'forecast_sha256': forecast_sha, 'scorer_sha256': sha(Path(__file__).read_bytes()),
            'dose_ng_per_ml': 20, 'cell_line': 'parental ATCC MCF10A',
            'protocol_limits': [
                'RNA comes from GSE24391. The three exon-array biological replicates followed '
                '24 h without EGF and 24 h in 1% horse serum.',
                'Protein comes from separate cultures plated 48 h in full medium then deprived for '
                '20 h in 0.9% horse serum. RPPA folds normalize to total lysate protein.',
                'The two assays are bulk, time-zero-relative and unpaired across studies. The model '
                'uses lumped cytoplasmic RNA and nuclear total-protein counts with fixed volumes.',
                'DUSP6 in GSE24391 was used to train the signaling-feedback background. The FOS/MYC '
                'numeric rows were reserved for this score. A completely independent RNA cohort '
                'or replicate-level uncertainty cannot be claimed.'],
            'assays': compare(observations(payload), document)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast', required=True, type=Path)
    parser.add_argument('--forecast-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.forecast, args.forecast_sha256), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
