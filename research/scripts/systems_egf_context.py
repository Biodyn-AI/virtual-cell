"""Study 854. Align only static Human Protein Atlas line summaries to study 738."""
import csv
from io import TextIOWrapper
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from scripts import systems_cell_profiles as normal


PLAN = '6ca3c45b53899fd9dd628f0ce33660ed1094f8d8512d46f926a734a4a7f15dae'
READER = '042d8a1262f1fb73263564dc9ca810e5b4f239041af30802dd2abe83acc4ccbb'
LINES = 'dfff13b235255203d00501e880e9062d85501c56d8d72b96a9e6f2def7ed073a'
ARCHIVE = 'e5b11779308c2720cfe89d9cb19932ad4c0c3fea0fa37e8c61a14d501995852a'
FILENAME = 'rna_celline.tsv.zip'
HEADER = ['Gene','Gene name','Cell line','TPM','pTPM','nTPM']
OMIT = ('ASC2telo differentiated','BJ hTERT+ SV40 Large T+','BJ hTERT+ SV40 Large T+ RasG12V')
URL = 'https://www.proteinatlas.org/'
CODE = ('scripts/systems_egf_context.py','tests/test_systems_egf_context.py')


def project(stream,roster,lines,n_ids,withhold):
    """Reuse the identity and duplicate checks of study 775 for all selected rows."""
    if list(lines)!=sorted(set(lines)) or not set(withhold)<set(lines):
        raise ValueError('Bad line roster')
    retained = set(lines)-set(withhold)
    omitted = {line:{} for line in withhold}

    def select():
        if next(stream,'').rstrip('\r\n').split('\t')!=HEADER:
            raise ValueError('Unexpected HPA layout')
        yield 'Gene\tGene name\tCell line\tnTPM\n'
        for row in stream:
            key,symbol,name,_,_,value = row.rstrip('\r\n').split('\t')
            if name in retained:
                yield f'{key}\t{symbol}\t{name}\t{value}\n'
            elif name in omitted and key not in omitted[name]:
                omitted[name][key] = symbol
            else:
                raise ValueError(f'Unexpected or repeated line {name!r}')

    fields = ('Cell line','nTPM')
    values,names,source,coding,stats = normal.profiles(select(),roster,fields,len(retained),n_ids)
    symbols = {row['ensembl']:row['reported'] for row in source}
    for line,entries in omitted.items():
        if not entries or any(symbols.get(key)!=sym for key,sym in entries.items()):
            raise ValueError(f'Inconsistent excluded line {line!r}')
    stats['withheld_rows'] = {name:len(rows) for name,rows in omitted.items()}
    stats['raw_rows'] = stats['rows']+sum(stats['withheld_rows'].values())
    with np.errstate(over='ignore',under='ignore'):
        line = values.astype(np.float32)
    if np.isinf(line).any() or (line==0).sum()!=stats['zeros'] or names.tolist()!=sorted(retained):
        raise ValueError('Line projection, overflow or underflow')
    return line,names,source,coding,stats


def verify(stream,roster,values,names,withhold):
    """Second pass maps pairs directly and checks every missing position and value."""
    reader = csv.reader(stream,delimiter='\t',strict=True)
    if next(reader,None)!=HEADER:
        raise ValueError('Header')
    rows = {(key,symbol):i for i,(symbol,_,key) in enumerate(roster) if key}
    columns = {name:j for j,name in enumerate(names)}
    if values.shape!=(len(roster),len(columns)) or values.dtype!=np.float32:
        raise ValueError('Replayed axes')
    replay = np.full_like(values,np.nan)
    for count,(key,symbol,name,_,_,number) in enumerate(reader,1):
        if count%262144==0:
            normal.ready()
        if name in withhold or number in ('','NA'):
            continue
        i = rows.get((key,symbol))
        if i is not None:
            replay[i,columns[name]] = number
    if not np.array_equal(replay,values,equal_nan=True):
        raise ValueError('Line profile mismatch')


def issue(dest):
    path = dest/'source'/FILENAME
    line_file = dest/'source/cell_lines.txt'
    code = {name:normal.digest(normal.REPO/name) for name in CODE}
    pins = {normal.REPO/key:pin for key,pin in code.items()}
    pins.update({path:ARCHIVE,line_file:LINES,dest/'plan.md':PLAN,
                 normal.REPO/'docs/repeat_systems_egf_context_plan.md':PLAN,
                 Path(normal.__file__):READER})
    pins.update({dest.parent/key:pin for key,pin in normal.SOURCES.items()})

    def check():
        for file,pin in pins.items():
            if normal.digest(file)!=pin:
                raise ValueError(f'Changed source {file}')

    normal.ready()
    check()
    lines = line_file.read_text().splitlines()
    with np.load(dest.parent/normal.CONTEXT,allow_pickle=False) as archive:
        genes = archive['genes']
    if genes.shape!=(19301,) or len(lines)!=1206 or path.stat().st_size!=205861141:
        raise ValueError('Unexpected coverage or size')
    with (dest.parent/normal.HGNC).open(encoding='utf-8') as stream:
        roster = normal.axis(stream,genes)
    with ZipFile(path) as archive:
        if archive.namelist()!=[path.stem]:
            raise ValueError('Unexpected ZIP members')
        with archive.open(path.stem) as body, TextIOWrapper(body,encoding='utf-8') as stream:
            values,names,source,coding,stats = project(stream,roster,lines,20162,OMIT)
        print('Projected',stats,flush=True)
        with archive.open(path.stem) as body, TextIOWrapper(body,encoding='utf-8') as stream:
            verify(stream,roster,values,names,OMIT)
        with archive.open(path.stem) as body:
            table_pin = normal.sha256_stream(body)
    normal.ready()
    check()
    ledgers = dest/'diagnostics'
    ledgers.mkdir()
    for key,rows in [('source',source),('coding',coding)]:
        with (ledgers/f'{key}.tsv').open('x',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    report = dict(study=854,plan=PLAN,code=code,reader=READER,prior=normal.SOURCES,
                  genes=len(genes),atlas='Human Protein Atlas 26.0',accessed='2026-12-19',
                  terms=URL+'about/licence',license='CC BY 4.0 for HPA copyrightable content. Third-party terms may apply.',
                  url=URL+'download/tsv/'+FILENAME,zip_sha256=ARCHIVE,tsv_sha256=table_pin,
                  roster_url=URL+'humanproteome/cell%2Bline/data',roster_sha256=LINES,
                  methods=URL+'humanproteome/cell%2Bline/method',line=stats,replay=True,
                  diagnostics={name:normal.digest(ledgers/name) for name in ('coding.tsv','source.tsv')})
    issued = dest/'issued'
    issued.mkdir()
    output = issued/'profiles.npz'
    fields = dict(genes=genes,line=values,line_names=names)
    with output.open('xb') as stream:
        np.savez_compressed(stream,**fields)
    with np.load(output,allow_pickle=False) as packet:
        if set(packet.files)!=set(fields):
            raise ValueError('Unexpected schema')
        for key,x in fields.items():
            np.testing.assert_array_equal(packet[key],x)
    report['files'] = {output.name:normal.digest(output)}
    receipt = issued/'issued.json'
    with receipt.open('x') as stream:
        json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
    print('Issued',normal.digest(receipt),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
