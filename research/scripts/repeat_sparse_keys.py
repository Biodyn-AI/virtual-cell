"""Metadata-only specimen and antibody keys for the seven-input blood panel."""
import csv
import gzip
from pathlib import Path
import re

import h5py


SITES = ('Stanford', 'Berlin')
INPUTS = ('CD3', 'CD25', 'CD27', 'CD45RO', 'CD69', 'CD127', 'CD279')
TARGETS = ('CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA')
SCHEDULE = ('Pre-vaccination', 'Primary_Day 1', 'Primary_Day 7',
            'Secondary_Baseline', 'Secondary_Day 1', 'Secondary_Day 7',
            'Tertiary_Baseline', 'Tertiary_Day 1', 'Tertiary_Day 7')
GEO = 'https://ftp.ncbi.nlm.nih.gov/geo/'
FILES = {'matrix':'matrix.mtx.gz', 'barcodes':'barcodes.tsv.gz', 'features':'features.tsv.gz'}
# Each target is matched by both catalog number and clone-qualified feature name.
STANFORD = (
    ('300475','CD3--UCHT1'), ('302643','CD25--BC96'), ('302847','CD27--O323'),
    ('304255','CD45RO--UCHL1'), ('310947','CD69--FN50'), ('351352','CD127--A019D5'),
    ('329955','CD279_PD-1--EH12-2H7'), ('317451','CD4--OKT4'), ('301067','CD8--RPA-T8'),
    ('301855','CD14--M5E2'), ('302259','CD19--HIB19'), ('362557','CD56--5-1H11'),
    ('304157','CD45RA--HI100'),
)


def samples(path):
    seen = set()
    for block in path.read_text().split('^SAMPLE = ')[1:]:
        gsm = block.splitlines()[0]
        if (not re.fullmatch(r'GSM\d+', gsm) or gsm in seen
                or re.findall(r'^!Sample_geo_accession = (.+)', block, re.M) != [gsm]
                or re.findall(r'^!Sample_organism_ch1 = (.+)', block, re.M) != ['Homo sapiens']):
            raise ValueError('Unexpected or repeated GEO accession')
        seen.add(gsm)
        fields = {}
        for key, value in re.findall(r'^!Sample_characteristics_ch1 = '
                                     r'(batch|time|participant id|particiant visit|tissue|cell type): (.*)', block, re.M):
            if key in fields or not value.strip():
                raise ValueError('Repeated or empty specimen descriptor')
            fields[key] = value
        yield gsm, fields, block


def stanford(root):
    chosen, visits, codes = {}, {}, {}
    for gsm, labels, block in samples(root/'GSE318946_gsm.soft'):
        person, visit, code = (labels[k] for k in ('participant id','time','particiant visit'))
        if (labels['tissue']!='Blood' or labels['cell type']!='PBMCs' or visit not in SCHEDULE
                or not code.startswith(person+'_') or visits.setdefault((person,visit),code)!=code
                or codes.setdefault((person,code),visit)!=visit):
            raise ValueError('Inconsistent participant and visit fields')
        title, = re.findall(r'^!Sample_title = (.+)', block, re.M)
        base = f'{GEO}samples/{gsm[:-3]}nnn/{gsm}/suppl/{gsm}_{title}_'
        urls = {key:base+suffix for key,suffix in FILES.items()}
        links = re.findall(r'^!Sample_supplementary_file_\d+ = (.+)', block, re.M)
        if sorted(u.replace('ftp://','https://') for u in links) != sorted(urls.values()):
            raise ValueError('Incorrect or incomplete Stanford files')
        chosen.setdefault((person,visit), []).append((gsm, labels['batch'], urls))
    repeated = sorted(v for (_,v), rows in chosen.items() if len(rows)>1)
    if (len(chosen)!=44 or len({p for p,v in chosen})!=22 or sum(map(len,chosen.values()))!=46
            or repeated!=['Pre-vaccination','Tertiary_Day 1']):
        raise ValueError('Changed Stanford schedule or repeat inventory')
    roster = {}
    for (person,visit), rows in chosen.items():
        gsm, batch, urls = min(rows)
        roster[gsm] = dict(site='Stanford', person=person, visit=visit, rank=SCHEDULE.index(visit),
                           batch=batch, urls=urls)
    return roster


def berlin_files(root):
    names = re.findall(r'href="(GSE355553_([A-Z]\d+)_sample_filtered_feature_bc_matrix.h5)"',
                       (root/'berlin.html').read_text())
    files = {prefix:GEO+'series/GSE355nnn/GSE355553/suppl/'+name for name,prefix in names}
    if len(files)!=24 or len(names)!=24:
        raise ValueError('Changed Berlin file roster')
    return files


def berlin_ids(root):
    """Keep only exact CSV-to-well matches. A barcode is unique within one well."""
    root = Path(root)
    files = berlin_files(root)
    wells, seen = {}, set()
    with gzip.open(root/'GSE355553_TS4_cell_metadata.csv.gz', 'rt') as stream:
        reader = csv.reader(stream)
        names = next(reader)
        columns = [names.index(k) for k in ('barcode','gem_well_file_prefix','participant','visit','fraction')]
        for row in reader:
            barcode, prefix, person, visit, fraction = (row[i] for i in columns)
            if (prefix!=person or not barcode or (prefix,barcode) in seen
                    or visit not in ('V1','V2') or fraction not in ('PBMC','CD4+')):
                raise ValueError('Ambiguous Berlin well or barcode assignment')
            seen.add((prefix,barcode))
            chosen = wells.setdefault(prefix,set())
            if visit=='V1' and fraction=='PBMC':
                chosen.add(barcode)
    linked = {k:v for k,v in wells.items() if k in files}
    if len(wells)!=32 or len(linked)!=23 or not all(linked.values()):
        raise ValueError('Changed Berlin baseline coverage')
    return linked


def inventory(root):
    root = Path(root)
    files = berlin_files(root)
    batches, libraries = {}, {}
    for _, labels, block in samples(root/'GSE355553_gsm.soft'):
        (prefix, kind), = re.findall(r'^!Sample_title = Participant ([A-Z]\d+), PBMC and CD4\+ T cells, '
                                     r'V1 and V2, (.+)', block, re.M)
        if prefix not in files or batches.setdefault(prefix,labels['batch'])!=labels['batch']:
            raise ValueError('Berlin well or batch mismatch')
        libraries.setdefault(prefix,[]).append(kind)
    expected = ['TCR V(D)J','antibody-derived tags + hashtags','gene expression']
    if set(files)!=set(libraries) or any(sorted(v)!=expected for v in libraries.values()):
        raise ValueError('Berlin library triplets incomplete')
    roster = stanford(root)
    for prefix in sorted(berlin_ids(root)):
        roster[prefix] = dict(site='Berlin', person=prefix, visit='V1', rank=0,
                              batch=batches[prefix], urls={'h5':files[prefix]})
    return roster


def markers(path, site):
    """Return original row positions, including any transcript rows preceding the ADTs."""
    if site=='Stanford':
        with gzip.open(path,'rt') as stream:
            rows = list(csv.reader(stream,delimiter='\t'))
        expected = [('TotalSeq-'+code,name+'-TSA') for code,name in STANFORD]
    elif site=='Berlin':
        with h5py.File(path,'r') as h5:
            features = h5['matrix/features']
            cols = [features[k].asstr()[:] for k in ('id','name','feature_type')]
        rows = list(zip(*cols,strict=True))
        expected = [(name,name+'_TotalSeqC') for name in INPUTS+TARGETS]
    else:
        raise ValueError('Unknown site')
    adt = [(i,a,b) for i,(a,b,kind) in enumerate(rows) if kind=='Antibody Capture']
    indices = []
    for code, name in expected:
        matches = [(i,a,b) for i,a,b in adt if a==code or b==name]
        if len(matches)!=1 or matches[0][1:]!=(code,name):
            raise ValueError(f'Missing, duplicate or mismatched antibody {name}')
        indices.append(matches[0][0])
    return len(rows), indices
