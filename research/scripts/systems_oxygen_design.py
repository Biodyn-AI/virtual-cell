"""Study 766. Collect fixed oxygen exposure labels and first-line table headers."""
import json
from pathlib import Path
import re
import sys
import time
import zlib

import requests

from scripts.systems_serum_design import BASE, GEO, REPO, get, parse, sha


PLAN = 'd87c9b717949e19c12e9d8d9581266407c7118a38beca624fb3dfa71e583adf6'
URLS = (
    BASE+'series/GSE104nnn/GSE104193/suppl/GSE104193_COUNTS_POLYSOME_01_new_pipeline.txt.gz',
    BASE+'series/GSE104nnn/GSE104193/suppl/GSE104193_COUNTS_POLYSOME_02_new_pipeline.txt.gz',
    BASE+'series/GSE243nnn/GSE243416/suppl/GSE243416_raw_counts.txt.gz',
)
STUDIES = (('Barcelona','GSE104193',32), ('Karolinska','GSE243416',30))


def expected():
    entries = {}
    for i, first in enumerate((2791576, 2791584), 1):
        for j, slot in enumerate(('reference', 'polysome')):
            for k, state in enumerate(('lower','higher')):
                entries['GSM'+str(first+4*j+k)] = ('Barcelona', slot, state, str(i))
    for j, state in enumerate(('higher','lower')):
        for k, slot in enumerate(('polysome','reference')):
            for i in range(4):
                entries['GSM'+str(7785394+8*j+4*k+i)] = ('Karolinska', slot, state, str(i+1))
    return entries


def check(key, record):
    if key not in expected():
        raise ValueError('Unplanned record')
    lab, slot, state, rep = expected()[key]
    hypoxia = state == 'higher'
    poly = slot == 'polysome'
    if lab == 'Barcelona':
        code = (65 if rep == '1' else 81) + int(hypoxia)
        title = f"{code}{'H' if hypoxia else 'N'}_{'Poly' if poly else 'Total'}"
        fields = {'title':title, 'cell line':'MDA-MB-231', 'replicate':'Biological replicate '+rep,
                  'barcode':'U'+str(int(key[3:])-2791576+774),
                  'treatment':'Hypoxia' if hypoxia else 'Normoxia',
                  'fraction':'Polysomal mRNA' if poly else 'Total mRNA'}
    else:
        treatment = 'hypoxia' if hypoxia else 'normoxia'
        title = f"T47D cells, {treatment}, {'polysomal' if poly else 'total'} RNA, biol rep {rep}"
        # Match the submitted metadata literally. Dose and duration are disputed.
        fields = {'title':title, 'cell line':'T47D', 'cell type':'Human breast cancer',
                  'treatment':treatment+(' (1% oxygen, 24 hrs)' if hypoxia else ' (20% oxygen, 24 hrs)'),
                  'rna type':'polysome-associated mRNA' if poly else 'total cytosolic mRNA'}
    if any(record.get(k) != v for k,v in fields.items()):
        raise ValueError('Unexpected label '+key)
    return dict(sample=key, lab=lab, fraction=slot, state=state, replicate=rep, title=title,
                labels=fields)


def header(stream):
    """Stop decompression exactly at the first line feed, even within a gzip block."""
    decoder = zlib.decompressobj(wbits=31)
    line = bytearray()
    for _ in range(16384):
        part = decoder.unconsumed_tail or stream.read(1)
        if not part:
            break
        char = decoder.decompress(part, max_length=1)
        if char == b'\n':
            columns = [s.strip('"') for s in line.decode('utf-8-sig').rstrip('\r').split('\t')]
            if (len(columns) >= 16 and len(set(columns)) == len(columns)
                    and all(s and not re.fullmatch(r'[+-]?[\d.]+(?:[eE][+-]?\d+)?',s)
                            for s in columns[1:])):
                return columns
            break
        line.extend(char)
    raise ValueError('No valid first-line header')


def fetch_header(url):
    if url not in URLS:
        raise ValueError('Unexpected source')
    headers = {'Range':'bytes=0-4095', 'Accept-Encoding':'identity'}
    with requests.get(url, timeout=(15,35), headers=headers, allow_redirects=False, stream=True) as response:
        span = response.headers.get('Content-Range','')
        match = re.fullmatch(r'bytes 0-4095/(\d+)', span)
        if (response.status_code != 206 or not match or int(match[1]) <= 4096
                or response.headers.get('Content-Length','4096') != '4096'
                or response.headers.get('Content-Encoding','identity') != 'identity'):
            raise ValueError('Unverified partial response '+str(response.status_code)+' '+span)
        return dict(url=url, header=header(response.raw), status=206, content_range=span,
                    length=response.headers.get('Content-Length'), modified=response.headers.get('Last-Modified'))


def write(path, fields):
    with path.open('x') as out:
        print(json.dumps(fields,indent=2),file=out)


def collect(root):
    if sha(root/'plan.md') != PLAN or sha(REPO/'docs/repeat_systems_oxygen_design_plan.md') != PLAN:
        raise ValueError('Different roster')
    files = root/'metadata'
    files.mkdir()
    for lab, series, size in STUDIES:
        url = GEO+'?acc='+series+'&targ=gsm&form=text&view=brief'
        with get(url) as response:
            metadata = parse(response.content.decode('utf-8'))
        wanted = {k for k,v in expected().items() if v[0] == lab}
        if len(metadata) != size or not wanted <= metadata.keys():
            raise ValueError('Sample universe mismatch')
        chosen = [check(k,metadata[k]) for k in sorted(wanted)]
        write(files/(series+'.json'), dict(source=url,records=chosen))
        print(series,len(chosen),flush=True)
        time.sleep(.55)
    for i, url in enumerate(URLS):
        info = fetch_header(url)
        write(files/f'header{i}.json',info)
        print(i,len(info['header']),flush=True)
        time.sleep(.55)
    inventory = {p.name:sha(p) for p in sorted(files.iterdir())}
    write(root/'issued.json',dict(study=766, plan=PLAN, code=sha(Path(__file__)), files=inventory))
    print('issued.json',sha(root/'issued.json'))


if __name__ == '__main__':
    collect(Path(sys.argv[1]).resolve())
