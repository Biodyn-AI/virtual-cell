"""Preserve all scheduled comparisons and summarize the registered decisions."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Changed archive {path}')
    with gzip.open(path) as f:
        return json.load(f)


def judge(rows,level):
    if sorted(r['draws'] for r in rows) not in ([16384],[16384,65536]):
        raise ValueError('Missing or duplicated bootstrap size')
    ok = all(r['gain']>0 and r['lower_'+level]>0 and min(r['omissions'])>0 for r in rows)
    return {'pass':ok,'adverse':any(r['upper_'+level]<0 for r in rows)}


def contrast(records,panels,required,level):
    entries = {p:judge(records[p],level) if records.get(p) else None for p in panels}
    ok = all(entries.values()) and all(entries[p]['pass'] for p in panels[:required])
    ok = ok and not any(entries[p]['adverse'] for p in panels[required:])
    return {'pass':ok,'components':entries}


def expected(study,endpoint):
    if study==722:
        tail = '_translated' if 'protein' in endpoint else ''
        return ['719.wide_filter'+tail,'717.concord_strict_main'+tail]
    if study in (723,729):
        return ['720.late_masked']
    if study==732:
        return ['731.coupled','726.coupled']
    raise ValueError('Unknown study')


def missing(labels,model,rows):
    names = {r['comparison'] for r in rows}
    if len(names)!=len(rows):
        raise ValueError('Repeated comparison')
    return set(labels)-{model}-names


def compact(endpoint,r):
    row = dict(endpoint=endpoint,**r)
    margins = row.pop('omissions')
    row.update(omissions_n=len(margins),omission_min=min(margins),omission_max=max(margins),
               omission_positive=sum(v>0 for v in margins))
    return row


def write_csv(path,rows):
    with path.open('x') as out:
        names = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(out,fieldnames=names,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def decisions(study,bank):
    interval = '98_75' if study==722 else '97_5'
    groups = {722:['GSE69822','OHSU','GSE152409','GSE282654'],
              723:['OHSU','GSE152409','GSE282654'],729:['OHSU','GSE152409','GSE282654'],
              732:['Weizmann','GSE69822','GSE33538','GSE53405']}[study]
    axes = {722:['coding','modeled'],723:['missing','coding'],729:[''],732:['coding','modeled']}[study]
    result = {}
    for model in expected(study,'rna'):
        result[model] = {}
        for kind in axes:
            panels = [k+('_'+kind if kind else '') for k in groups]
            keys = {k for m,k in bank if m==model and '%:' not in k}
            result[model][kind or 'absent'] = {
                k:contrast(bank[model,k],panels,len(groups)-2,interval) for k in sorted(keys)}
    return dict(study=study,interval=interval,descriptive_only=study==729,assessments=result)


def export(dest,pin):
    root = dest/'scores'
    record = read(root/'comparisons.json.gz',pin)
    n = record['study']
    coverage = [dict(endpoint=k,**v) for k,v in record['coverage'].items()]
    skipped = record.get('skipped',{})
    if (len(record['files'])+len(skipped)!={722:44,723:28,729:6,732:44}[n]
            or len(coverage)!={722:36,723:22,729:5,732:36}[n]):
        raise ValueError('Incomplete endpoint ledger')
    pages,bank,table = {},{},[]
    groups = {'field','own_pairs','new','historical','single'}
    for key,sha in record['files'].items():
        folder = root/key
        report = read(folder/'comparisons.json.gz',sha)
        if report['seed']!=637 or digest(folder/'totals.npz')!=report['totals']:
            raise ValueError('Wrong seed or totals')
        axis = 'protein' if 'protein' in key else 'rna'
        labels = record['labels'] if n in (723,729) else record['models'][axis]
        pages[key] = report
        again = False
        for draws,stats in report['runs'].items():
            if list(stats)!=expected(n,key):
                raise ValueError('Unexpected nominee')
            for model,entries in stats.items():
                extras = {'controls'} if n!=732 else {'previous_direct'}
                if n in (723,729):
                    extras.add('same_source')
                if n==732:
                    extras |= {'direct','direct_single'} if model=='731.coupled' else {'original'}
                if missing(set(labels)|groups|extras,model,entries):
                    raise ValueError('Missing contrast')
                for r in entries:
                    if (r['model']!=model or r['draws']!=int(draws)
                            or len(r['omissions'])!=len(report['genes_by_chromosome'])):
                        raise ValueError('Malformed contrast')
                    if r['comparison'] in ('field','new','direct','original') and r['gain']>0:
                        again = True
                    bank.setdefault((model,r['comparison']),{}).setdefault(key,[]).append(r)
                    table.append(compact(key,r))
        if list(report['runs'])!=(['16384','65536'] if again else ['16384']):
            raise ValueError('Missing repeat')
    checks = decisions(n,bank)
    checks.update(digest=pin,panels=len(pages),rows=len(table),skipped=skipped)
    out = dest/'tables'
    out.mkdir()
    write_csv(out/'summary.csv',table)
    write_csv(out/'coverage.csv',coverage)
    with (out/'decisions.json').open('x') as f:
        json.dump(checks,f,indent=2,allow_nan=False)
        f.write('\n')
    with (out/'comparisons.json.gz').open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=5) as z:
            z.write(json.dumps(dict(receipt=record,digest=pin,panels=pages),
                               separators=(',',':'),allow_nan=False).encode())
    print(n,len(table),len(pages),digest(out/'comparisons.json.gz'))


if __name__=='__main__':
    export(Path(sys.argv[1]),sys.argv[2])
