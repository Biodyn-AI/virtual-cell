"""Build a T47D model-input column from an independent CCLE RNA release."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import urllib.request


PORTAL = 'https://www.cbioportal.org/api'
PROFILE = 'ccle_broad_2019_rna_seq_mrna'
SAMPLES = dict(MCF7='MCF7', MDAMB231='MDA-MB-231', BT474='BT-474', SKBR3='SK-BR-3')


def fetch_json(url, directory, name):
    path = directory / (name + '.json')
    if not path.exists():
        with urllib.request.urlopen(url, timeout=45) as handle:
            content = handle.read()
        json.loads(content)
        path.write_bytes(content)
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with args.original.open() as handle:
        reader = csv.DictReader(handle)
        fields = [*reader.fieldnames, 'T47D']
        rows = list(reader)

    def convert(row):
        gene = row['']
        metadata = fetch_json(PORTAL + '/genes/' + gene, args.directory, gene + '_id')
        values = fetch_json(f"{PORTAL}/molecular-profiles/{PROFILE}/molecular-data?entrezGeneId={metadata['entrezGeneId']}&sampleListId=ccle_broad_2019_all", args.directory, gene)
        rpkm = {r['sampleId']: float(r['value']) for r in values}
        # Preserve the author's input scale using overlapping stocks. No stimulated responses enter this conversion.
        factors = [float(row[column]) / rpkm[cell + '_BREAST'] for cell, column in SAMPLES.items()
                   if float(row[column]) > 0 and rpkm[cell + '_BREAST'] > 0]
        if not factors:
            raise ValueError('No reference stock overlap for ' + gene)
        row['T47D'] = median(factors) * rpkm['T47D_BREAST']
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        converted = list(pool.map(convert, rows))
    with args.output.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(converted)


if __name__ == '__main__':
    main()
