"""Study 775. Align aggregate Human Protein Atlas RNA profiles to the 622 axis."""
from collections import Counter
import csv
from hashlib import sha256
from io import TextIOWrapper
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PLAN = '980055edce077c31d9ab2c564add1f69b9cfcf386e2ece6aea3616cf60f8e615'
CODE = ('scripts/systems_cell_profiles.py','tests/test_systems_cell_profiles.py')
HGNC = '2026-12-18-systems-cell/sources/hgnc_complete_set.txt'
CONTEXT = '2026-12-18-systems-decay-atlas/issued/context.npz'
SOURCES = {
    HGNC: '40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea',
    CONTEXT: 'b92527a5e95b73ce93c863049c3abb2c9cd7673e95e83d0f59e1de351424adcc',
}
TABLES = {
    'cell': ('rna_single_cell_type.tsv.zip', ('Cell type','nCPM'), 155,
             '2fdc5094f0182400e6a611ddf66b1251a4c703e45ae0ef72196fae62452160de'),
    'tissue': ('rna_tissue_consensus.tsv.zip', ('Tissue','nTPM'), 51,
               '1238e89fb1094c031db0b44cba9ed97e69f2465bdcc9065d13771fd05414108b'),
}
ENSEMBL = re.compile('ENSG[0-9]{11}')


def ready():
    if sys.platform == 'darwin':
        while subprocess.check_output(
                ['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip() != b'1':
            time.sleep(10)


def digest(path):
    with path.open('rb') as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    checksum = sha256()
    for block in iter(lambda: stream.read(1024*1024), b''):
        checksum.update(block)
    return checksum.hexdigest()


def axis(stream, expected):
    roster = sorted((row['symbol'],row['hgnc_id'],row['ensembl_gene_id'])
                    for row in csv.DictReader(stream,delimiter='\t')
                    if row['status']=='Approved' and row['locus_group']=='protein-coding gene')
    names = [name for name,_,_ in roster]
    hgnc = {key for _,key,_ in roster}
    ids = [key for _,_,key in roster if key]
    if (names!=list(expected) or '' in names or '' in hgnc or len(set(names))!=len(names)
            or len(hgnc)!=len(names) or len(ids)!=len(set(ids))
            or not all(ENSEMBL.fullmatch(key) for key in ids)):
        raise ValueError('Ambiguous, malformed or changed coding axis')
    return roster


def profiles(stream, roster, header, width, n_ids):
    """Track every source row, including those outside the approved coding subset."""
    reader = csv.reader(stream,delimiter='\t',strict=True)
    if next(reader,None)!=['Gene','Gene name',*header]:
        raise ValueError('Wrong HPA table or units')
    lookup = {key:i for i,(_,_,key) in enumerate(roster) if key}
    values = np.full((len(roster),width), np.nan)
    records, columns, seen = {}, {}, {}
    for number,(key,symbol,context,raw) in enumerate(reader,1):
        if number % 262144 == 0:
            ready()
        if key not in records:
            if not ENSEMBL.fullmatch(key) or len(records)==n_ids:
                raise ValueError(f'Bad source identifier or count at {number}')
            approved = roster[lookup[key]][0] if key in lookup else ''
            status = 'outside_axis' if not approved else (
                'matched' if approved==symbol else 'symbol_conflict')
            records[key] = dict(ensembl=key,reported=symbol,approved=approved,
                                status=status,rows=0,missing=0,zeros=0)
            seen[key] = 0
        entry = records[key]
        if not context.strip() or symbol!=entry['reported']:
            raise ValueError(f'Empty context or inconsistent source name at {number}')
        j = columns.setdefault(context,len(columns))
        # A small bit mask catches duplicates even on excluded or empty rows.
        if j>=width or seen[key] & (1<<j):
            raise ValueError(f'Unexpected or repeated context at {number}')
        seen[key] |= 1<<j
        entry['rows'] += 1
        if raw in ('','NA'):
            entry['missing'] += 1
            continue
        value = float(raw)
        if not math.isfinite(value) or value<0:
            raise ValueError(f'Bad expression value at {number}')
        entry['zeros'] += int(value==0)
        if entry['status']=='matched':
            values[lookup[key],j] = value
    if len(columns)!=width or len(records)!=n_ids:
        raise ValueError('Incomplete identifier or context roster')

    coding = []
    for name,hgnc,key in roster:
        entry = records.get(key,{})
        status = entry.get('status','absent' if key else 'no_ensembl')
        measured = entry['rows']-entry['missing'] if status=='matched' else 0
        coding.append(dict(symbol=name,hgnc_id=hgnc,ensembl=key,reported=entry.get('reported',''),
                           status=status,measured=measured,missing=width-measured))
    source = [records[key] for key in sorted(records)]
    matched = [row for row in source if row['status']=='matched']
    rows = sum(row['rows'] for row in source)
    excluded = sum(row['rows'] for row in source if row['status']!='matched')
    missing = sum(row['missing'] for row in matched)
    zeros = sum(row['zeros'] for row in matched)
    observed = np.isfinite(values).sum(axis=1)
    if (observed.tolist()!=[row['measured'] for row in coding]
            or rows!=excluded+missing+observed.sum() or zeros!=(values==0).sum()):
        raise ValueError('Source accounting failed')
    stats = dict(units=header[1],contexts=width,source_ids=len(source),
                 source_status=Counter(row['status'] for row in source),
                 coding_status=Counter(row['status'] for row in coding),
                 rows=rows,excluded_rows=excluded,source_grid_absent=n_ids*width-rows,
                 source_missing_values=sum(row['missing'] for row in source),
                 matched_missing_values=missing,measured=int(observed.sum()),zeros=zeros,
                 missing=int(values.size-observed.sum()),complete=int((observed==width).sum()),
                 partial=int(((observed>0)&(observed<width)).sum()))
    names = sorted(columns)
    return values[:,[columns[name] for name in names]], np.array(names), source, coding, stats


def table(path, roster, header, width, n_ids):
    with ZipFile(path) as archive:
        if archive.namelist()!=[path.stem]:
            raise ValueError('Unexpected archive members')
        with archive.open(path.stem) as raw, TextIOWrapper(raw,encoding='utf-8') as stream:
            return profiles(stream,roster,header,width,n_ids)


def issue(dest):
    inputs = {dest.parent/name:pin for name,pin in SOURCES.items()}
    inputs.update({dest/'source'/name:pin for name,_,_,pin in TABLES.values()})
    inputs[dest/'plan.md'] = PLAN
    inputs[REPO/'docs/repeat_systems_cell_profiles_plan.md'] = PLAN
    code = {name:digest(REPO/name) for name in CODE}
    inputs.update({REPO/name:pin for name,pin in code.items()})
    issued, audit = dest/'issued', dest/'diagnostics'
    packet, receipt = issued/'profiles.npz', issued/'issued.json'
    ledgers = {audit/f'{key}_{side}.tsv' for key in TABLES for side in ('source','coding')}
    allowed = {p.resolve() for p in set(inputs)|ledgers|{packet,receipt}}

    def guard(event,args):
        if event=='open' and isinstance(args[0],(bytes,str)):
            path = Path(os.fsdecode(args[0])).resolve()
            if dest.parent.parent in path.parents and path not in allowed:
                raise PermissionError(f'Unexpected project archive path {path}')

    sys.addaudithook(guard)
    ready()
    for path,pin in inputs.items():
        if digest(path)!=pin:
            raise ValueError(f'Changed source {path}')
    with np.load(dest.parent/CONTEXT,allow_pickle=False) as reference:
        genes = reference['genes']
    if genes.shape!=(19301,):
        raise ValueError('Changed gene count')
    with (dest.parent/HGNC).open(encoding='utf-8') as stream:
        roster = axis(stream,genes)
    audit.mkdir()
    fields = dict(genes=genes)
    report = dict(study=775,plan=PLAN,code=code,genes=len(genes),prior=SOURCES,
                  atlas='Human Protein Atlas 26.0',accessed='2026-12-18',
                  license='CC BY 4.0 for HPA copyrightable content. Third-party terms may apply.',
                  terms='https://www.proteinatlas.org/about/licence',tables={})
    for key,(name,header,width,pin) in TABLES.items():
        ready()
        path = dest/'source'/name
        matrix,names,source,coding,stats = table(path,roster,header,width,20162)
        fields[key], fields[key+'_names'] = matrix,names
        for side,rows in [('source',source),('coding',coding)]:
            with (audit/f'{key}_{side}.tsv').open('x',encoding='utf-8',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
        with ZipFile(path) as archive, archive.open(path.stem) as raw:
            stats.update(url='https://www.proteinatlas.org/download/tsv/'+name,
                         zip_sha256=pin,tsv_sha256=sha256_stream(raw))
        report['tables'][key] = stats
        del source,coding
    if any(digest(path)!=pin for path,pin in inputs.items()):
        raise ValueError('Input changed during build')
    ready()
    report['diagnostics'] = {p.name:digest(p) for p in sorted(ledgers)}
    issued.mkdir()
    with packet.open('xb') as stream:
        np.savez_compressed(stream,**fields)
    with np.load(packet,allow_pickle=False) as check:
        if set(check.files)!=set(fields):
            raise ValueError('Unexpected profile schema')
        for key,expected in fields.items():
            np.testing.assert_array_equal(check[key],expected)
    report['files'] = {packet.name:digest(packet)}
    with receipt.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print('Issued',digest(receipt),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
