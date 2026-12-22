"""HRT reference sets on the same coding axis as studies 622 and 652."""
from collections import defaultdict, Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

PLAN = '671c176a5da7165c8ea6f7e75bcd2ba94553258d3693d7b37a2d56c0a8771f4b'
HGNC = '40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea'
META = '28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264'
SOURCES = {
    'Housekeeping_GenesHuman': ('de52e9a9f23aa8d159183f6ba61de8461a065a07fe445f7736414883bf8e71ba',
        ('Ensembl','Gene.name','Refseq','CCDS.ID'),2833,2176),
    'Housekeeping_TranscriptsHuman': ('5aadbcd986d98c744a0dab3dd7f1c65dd9a53afaab13465c22e5b66ca3780945',
        ('Ensembl','Gene_symbol','Chromosome','Start position','End position'),2158,2045),
    'Human_Mouse_Common': ('550ffcdc763ddda860ee2a8ec4e64cf9d80383eb263f92b1b7563699255b8a12',
        ('Mouse','Human'),1130,1129)}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def column(rows,count,unique,transcript):
    names = [row[1] for row in rows]
    if (len(rows)!=count or len(set(names))!=unique or len(set(row[0] for row in rows))!=count
            or any(not isinstance(s,str) or not re.fullmatch('[A-Za-z0-9._-]+',s) for s in names)
            or (transcript and any(not re.fullmatch('ENST[0-9]+',str(r[0])) for r in rows))):
        raise ValueError('Different source identifiers')
    return names


def membership(rows,genes,lists):
    current,old = {},defaultdict(set)
    for r in rows:
        if r['status']!='Approved':
            continue
        name = r['symbol']
        if name in current:
            raise ValueError('Duplicate current symbol')
        current[name] = r['locus_group']=='protein-coding gene'
        for previous in r['prev_symbol'].split('|'):
            if previous:
                old[previous].add(name)
    if len(lists)!=3 or sorted(g for g in current if current[g])!=list(genes):
        raise ValueError('Different coding or collection axis')
    def resolve(g):
        if g in current:
            return (g,'current') if current[g] else ('','noncoding')
        if len(old[g])>1:
            return '','ambiguous'
        if not old[g]:
            return '','unresolved'
        name, = old[g]
        return (name,'previous') if current[name] else ('','noncoding')
    reasons = {k:resolve(k) for k in sorted(set().union(*lists))}
    sets = [{reasons[k][0] for k in column}-{''} for column in lists]
    flags = np.stack([np.isin(genes,sorted(s)) for s in sets],1)
    return np.column_stack([flags,flags.all(1)]),reasons


def issue(folder,hgnc,meta):
    import openpyxl
    plan = Path(__file__).resolve().parents[1]/'docs/repeat_systems_reference_genes_plan.md'
    if (digest(plan),digest(hgnc),digest(meta))!=(PLAN,HGNC,META):
        raise ValueError('Source mismatch')
    lists = []
    for stem,(pin,header,count,unique) in SOURCES.items():
        path = folder/(stem+'.xlsx')
        if digest(path)!=pin:
            raise ValueError('Unexpected workbook')
        workbook = openpyxl.load_workbook(path,read_only=True,data_only=False)
        try:
            if workbook.sheetnames!=[stem]:
                raise ValueError('Workbook tabs')
            names,*rows = list(workbook.active.values)
            if names!=header:
                raise ValueError('Unexpected columns')
            lists.append(column(rows,count,unique,header[0]=='Ensembl'))
        finally:
            workbook.close()
    with np.load(meta) as f:
        genes = f['genes']
    with hgnc.open() as f:
        flags,reasons = membership(csv.DictReader(f,delimiter='\t'),genes,lists)
    out = folder/'issued'
    out.mkdir()
    counters = [Counter(v) for v in lists]
    with (out/'symbols.csv').open('x') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['source','approved','reason',*SOURCES])
        for name,(mapped,reason) in reasons.items():
            writer.writerow([name,mapped,reason,*[counts[name] for counts in counters]])
    with (out/'reference.npz').open('xb') as f:
        np.savez_compressed(f,genes=genes,flags=flags,names=['gene','transcript','conserved','all'])
    note = dict(study=663,plan=PLAN,hgnc=HGNC,meta=META,code=digest(Path(__file__)),
        sources=SOURCES,counts=flags.sum(0).tolist(),
        resolution=[Counter(reasons[g][1] for g in set(v)) for v in lists],
        files={k:digest(out/k) for k in ('symbols.csv','reference.npz')})
    with (out/'issued.json').open('x') as f:
        print(json.dumps(note,indent=2),file=f)
    print(note['counts'],note['resolution'],digest(out/'issued.json'))


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
