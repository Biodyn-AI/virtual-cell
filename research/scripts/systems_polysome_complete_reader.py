"""Study 836. Offline matrix reader plus an explicitly invoked authenticated transport."""
from collections import Counter
import csv
import io
import re
from urllib.request import build_opener, Request

import numpy as np

from scripts import systems_oxygen_roster as roster
from scripts.systems_redistribution_acquisition import NoRedirect, transfer, digest as file_digest
from scripts.systems_serum_reader import REPO, digest, receipt, require, safe, unpack


PLAN = '121ebfc42f5231351bc2a0998c4ff56596d830765b3cf352ab2b903023f0218d'
DESIGN = 'cb6e5d71cbda897b7c03c984db67503aec5045a80cc683b4064bc8b0adf18d1f'
LOCK = 'ea4b6ac1aa9a11ad215a79f6b3c38251d5a4b32cd1589e70dc8cac0242d81984'
PREVIOUS = 'a66f6134034ee8435c9fdffa7b54008d09c50cabb17007a3091cb22cde246d92'
CODE = ('docs/repeat_systems_polysome_complete_reader_plan.md','scripts/systems_polysome_complete_reader.py',
        'tests/test_systems_polysome_complete_reader.py','scripts/systems_oxygen_roster.py',
        'scripts/systems_serum_roster.py','scripts/systems_serum_reader.py',
        'scripts/systems_redistribution_acquisition.py','scripts/systems_redistribution_reader.py',
        'scripts/systems_hacat_reader.py','results/systems_polysome_complete_issued.json')
REPS = {'NCI':5,'Indiana':3,'Curie':3}
PANELS = ({'NCI','Indiana'},{'Curie'})
COUNTS = re.compile(r'[0-9]{1,16}')


def stamp():
    return {path:file_digest(safe(REPO,path)) for path in CODE}


def first_line(site,entry):
    text = entry['delimiter'].join(entry['header'])
    line = ('\ufeff'+text+'\r\n' if site=='Curie' else text+'\n').encode()
    require(digest(line)==entry['header_sha256'],'Header receipt mismatch')
    return line


def slots(site,entry):
    """Derive each slot twice, by original sample group and by signed column selection."""
    n = REPS[site]
    indices = [2,3,4,5,6] if site=='NCI' else [1,2,3]
    missing = ['GSM2480997'] if site=='NCI' else []
    require(entry['eligible'] and entry['replicates']==n and entry['indices']==indices
            and entry['missing']==missing and entry['annotation']==[0]
            and set(entry['columns'])==set(entry['samples'])-set(missing)
            and sorted(entry['columns'].values())==list(range(1,len(entry['header']))),'Incomplete source grid')
    selected = []
    for arm in ('control','treated'):
        for fraction in ('input','poly'):
            cols = entry['selected'][arm][fraction]
            for k,j in zip(indices,cols,strict=True):
                [gsm] = [key for key,v in entry['samples'].items() if v['group']==[arm,fraction,k]]
                require(j==entry['columns'][gsm] and
                        (site=='Curie' or entry['header'][j]==gsm),'Incorrect sample position')
                selected.append(j)
    require(sorted(selected+entry['excluded'])==list(range(1,len(entry['header'])))
            and len(selected)==4*n,'Unexpected exclusions')
    return selected


def specification():
    require(file_digest(safe(REPO,CODE[0]))==PLAN,'Reader plan changed')
    report = receipt(safe(REPO,CODE[-1]),DESIGN)
    files = report['files']
    require(report['study']==834 and report['lock']==LOCK and report['previous']==PREVIOUS
            and report['primary_pair'] and set(files)==set(REPS),'Unverified source freeze')
    for site,entry in files.items():
        require(entry['url'].startswith('https://ftp.ncbi.nlm.nih.gov/geo/')
                and entry['delimiter']==(';' if site=='Curie' else '\t')
                and entry['size']>256 and len(entry['ranges'])==1 and entry['ranges'][0]['status']==206
                and entry['ranges'][0]['content_range']=='bytes 0-255/'+str(entry['size']),'Source changed')
        first_line(site,entry)
        slots(site,entry)
    return files


def authenticate(site,body,entry):
    require(isinstance(body,bytes) and len(body)==entry['size']
            and digest(body[:256])==entry['ranges'][0]['sha256'],'Changed compressed source')
    table = unpack(body)
    line = first_line(site,entry)
    require(len(table)>len(line) and table.startswith(line),'Changed or empty table')
    return table


def fetch(site):
    """No automatic acquisition. A separately authorized wrapper owns downstream locks and caching."""
    require(site in REPS,'Unknown laboratory')
    entry = specification()[site]
    url = entry['url']
    request = Request(url,headers={'Accept-Encoding':'identity','User-Agent':'VirtualCell-study836/1'})
    with build_opener(NoRedirect()).open(request,timeout=180) as response:
        body = transfer(response,url,entry)
    authenticate(site,body,entry)
    return body


def resolve(site,keys,ref):
    """Malformed and compound keys may veto competing claims, never authorize one."""
    require(keys and all(not all(key==str(j) for j,key in enumerate(keys,start)) for start in (0,1)),
            'Empty roster or possible row counter')
    permitted = {'entrez'}
    if site=='Curie':
        permitted.add('ensembl')
        if not any(roster.ENTREZ.fullmatch(k) or roster.serum.STABLE.fullmatch(k) for k in keys):
            permitted = {'symbol'}
    claims = Counter(i for key in keys for i in roster.collisions(key,ref))
    mapping = {}
    for j,key in enumerate(keys):
        mode,i = roster.identify(key,ref)
        if mode in permitted and i is not None and claims[i]==1 and ref.chromosome[i] in roster.CHROMOSOMES:
            require(i not in mapping,'Conflicting gene')
            mapping[i] = j
    return mapping


def count(text):
    require(COUNTS.fullmatch(text),'Expected decimal digits only')
    value = int(text)
    require(value<2**53,'Expected an exactly representable count')
    return value


def parse(site,body,entry,ref):
    table = authenticate(site,body,entry)
    selected = slots(site,entry)
    width = len(entry['header'])
    keys,values = [],[]
    stream = io.TextIOWrapper(io.BytesIO(table),encoding='utf-8-sig',newline='')
    next(stream)  # Authenticated exact first line, including the original terminator.
    try:
        for line in stream:
            require('\0' not in line and line.count(entry['delimiter'])==width-1,'Wrong field boundaries')
            fields = next(csv.reader([line],delimiter=entry['delimiter'],strict=True))
            require(len(fields)==width,'Wrong row width')
            keys.append(fields[0])
            values.append([count(fields[col]) for col in selected])
    except (UnicodeError,csv.Error):
        raise ValueError('Malformed matrix encoding') from None
    mapping = resolve(site,keys,ref)
    matrix = np.asarray(values,dtype=np.float64).reshape(-1,2,2,REPS[site])
    return {i:matrix[j] for i,j in mapping.items()}


def align(panels,ref,min_genes=10000,min_chromosomes=20):
    require(set(panels) in PANELS,'Mixed or missing laboratory')
    common = np.array(sorted(set.intersection(*(set(v) for v in panels.values()))),dtype=np.int64)
    require(len(common)>=min_genes and len({ref.chromosome[i] for i in common})>=min_chromosomes,
            'Insufficient shared coding support')
    return {k:dict(common=common.copy(),raw=np.stack([rows[i] for i in common])) for k,rows in panels.items()}


def read(bodies):
    """No network, partial panel, expression filter, target computation or output write."""
    require(isinstance(bodies,dict) and set(bodies) in PANELS,'Expected the primary pair or Curie alone')
    specs = specification()
    ref = roster.reference()
    panels = {site:parse(site,body,specs[site],ref) for site,body in bodies.items()}
    return align(panels,ref)
