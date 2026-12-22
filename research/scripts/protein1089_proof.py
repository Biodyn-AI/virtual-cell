"""Audit feature identities, aggregate catalog checks and published release metadata only."""
import gzip
import json
from pathlib import Path
import re
import sys
import urllib.request
from scripts.protein1089_manifest import UCSD,COPENHAGEN,allowed,sha

MARKERS = ['CD3','CD25','CD27','CD127','CD279','CD4','CD8','CD14','CD19','CD56','CD45RA']
GENES = ['CD3D','CD3E','CD3G','IL2RA','CD27','IL7R','PDCD1','CD4','CD8A','CD8B','CD14','CD19','NCAM1','PTPRC']
TAG = re.compile(r'ANTIBODY[ _-]?CAPTURE|AB[ _-]?SEQ|TOTAL[ _-]?SEQ|CITE[ _-]?SEQ|(?:^|[^A-Z0-9])ADT(?:$|[^A-Z0-9])',re.I)
ACCESS = {
    'ena':'https://www.ebi.ac.uk/ena/portal/api/count?result=read_run&query=study_accession%3D%22PRJNA1196956%22',
    'sra':'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=sra&term=PRJNA1196956%5BBioProject%5D&retmode=json&retmax=0',
}
RECEIPT = '98ed4ed6f0704a6a7b58d889a4143313b6fa6034a5ea1bf45a4509f7ceff1d6c'


def confirm(path,record):
    body = path.read_bytes()
    if len(body)!=record['bytes'] or sha(body)!=record['sha256']:
        raise ValueError('Compressed dictionary changed')
    actual = gzip.decompress(body)
    if sha(actual)!=record['uncompressed']:
        raise ValueError('Decompressed dictionary changed')
    return actual


def summarize(text):
    rows = [s.split('\t') for s in text.splitlines()]
    width = {len(row) for row in rows}
    if width not in ({2},{3}):
        raise ValueError('Unexpected dictionary layout')
    names = {t for row in rows for t in row[:2]}
    tagged = [row for row in rows if any(TAG.search(t) for t in row)]
    proven = set()
    for row in tagged:
        for v in row[:2]:
            target = re.sub(r'^(?:ADT|AbSeq)[_. -]|[_. -](?:ADT|AbSeq)$','',v,flags=re.I)
            proven.add('CD8' if target=='CD8a' else target)
    return dict(feature_rows=len(rows),columns=len(rows[0]),unique_features=len(set(map(tuple,rows))),
                two_identical_columns=width=={2} and all(a==b for a,b in rows),
                literal_names=[k for k in MARKERS if k in names],
                transcript_symbols=[k for k in GENES if k in names],
                modality_identifiers=len(tagged),explicit_proteins=[k for k in MARKERS if k in proven])


def release(root):
    # The APIs supply an aggregate search count, with retrieval of individual records disabled.
    results = {}
    for provider,url in ACCESS.items():
        path = root/(provider+'_catalog_count.txt')
        if not path.exists():
            with urllib.request.urlopen(url,timeout=12) as response:
                body = response.read(5000)
            path.write_bytes(body)
        body = path.read_bytes()
        if provider=='sra':
            record = json.loads(body)['esearchresult']
            assert record['retmax']=='0' and not record['idlist']
            n = int(record['count'])
        else:
            title,number = body.decode().strip().splitlines()
            assert title=='count'
            n = int(number)
        results[provider] = dict(url=url,sha256=sha(body),public_run_hits=n)
    return results


def copenhagen(parent,root):
    content = (parent/'catalog/GSE284075.txt').read_bytes()
    assert sha(content)==COPENHAGEN
    entries = [s for s in content.decode().split('^SAMPLE = ')[1:]
               if s.splitlines()[1].endswith('PBMCs ex vivo') and 'second timepoint' not in s.splitlines()[1]]
    keys = sorted({line.split(' = ')[1].split(':')[0] for s in entries for line in s.splitlines()
                   if line.startswith('!Sample_characteristics_ch1 = ')})
    return dict(catalog=COPENHAGEN,first_ex_vivo_records=len(entries),attribute_keys=keys,
                cellbender_protocols=sum('CellBender' in s for s in entries),
                multiple_wells_notice=sum('multiple reaction wells' in s for s in entries),
                independent_pool_count=None,project='PRJNA1196956',release_search=release(root))


def run(parent,root):
    receipt = (root/'retrieval.json').read_bytes()
    assert sha(receipt)==RECEIPT
    records = json.loads(receipt)['dictionaries']
    assert len(records)==15 and {r['url'] for r in records.values()}==allowed()
    files = {}
    for gsm,record in records.items():
        assert record['file']==record['url'].split('/')[-1] and record['file'].startswith(gsm+'_')
        text = confirm(root/'dictionaries'/record['file'],record).decode()
        files[gsm] = dict(**record,**summarize(text))
    report = dict(ucsd_catalog=UCSD,receipt=RECEIPT,requested=MARKERS,dictionaries=files,
                  distinct_uncompressed=len({r['uncompressed'] for r in records.values()}),
                  complete=sum(r['explicit_proteins']==MARKERS for r in files.values()),
                  copenhagen=copenhagen(parent,root))
    with (root/'proof.json').open('x') as out:
        json.dump(report,out,indent=2)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
