"""Read only whitelisted experimental cells from the public glioma XLSX sheets."""
from hashlib import sha256
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile


def partition(ids):
    if len(set(ids))!=len(ids):
        raise ValueError('Resolve duplicate culture aliases before splitting')
    ordered=sorted(ids,key=lambda name:sha256(('pancrispr-gbm-local-v1/'+name).encode()).digest())
    return ordered[::2],ordered[1::2]


def shortage(donors,landmarks,selected_only):
    reasons=[]
    if selected_only:
        reasons.append('Outcomes were selected across donors on measured gene fitness')
    if donors<20:
        reasons.append(f'{donors} distinct GSC donors are below the required 20')
    if landmarks<20:
        reasons.append(f'{landmarks} available L200 genes are below the required 20')
    return reasons


def sheet_paths(archive):
    workbook=ET.fromstring(archive.read('xl/workbook.xml'))
    relationships=ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
    targets={rel.get('Id'):rel.get('Target') for rel in relationships}
    out={}
    for sheet in workbook.findall('.//{*}sheet'):
        key=next(value for attr,value in sheet.attrib.items() if attr.endswith('}id'))
        path=targets[key]
        out[sheet.get('name')]=path.lstrip('/') if path.startswith('/') else posixpath.normpath(posixpath.join('xl',path))
    return out


def shared_strings(archive):
    if 'xl/sharedStrings.xml' not in archive.namelist():
        return []
    root=ET.fromstring(archive.read('xl/sharedStrings.xml'))
    return [''.join(t.text or '' for t in entry.findall('.//{*}t')) for entry in root]


def contents(cell,strings):
    if cell is None:
        return ''
    kind=cell.get('t')
    if kind=='inlineStr':
        return ''.join(t.text or '' for t in cell.findall('.//{*}t'))
    value=cell.find('{*}v')
    if value is None or value.text is None:
        return ''
    return strings[int(value.text)] if kind=='s' else value.text


def col_index(cell):
    letters=re.match('[A-Z]+',cell.get('r')).group()
    value=0
    for char in letters:
        value=value*26+ord(char)-64
    return value


def table_rows(archive,member):
    with archive.open(member) as stream:
        for _,element in ET.iterparse(stream,events=('end',)):
            if element.tag.endswith('}row'):
                yield int(element.get('r')),{col_index(c):c for c in element.findall('{*}c')}
                element.clear()


def read_allowed(path,sheet,requested,gene_column,header_row):
    """Only decode measurement values listed in a gene-to-column allowlist."""
    measurements={}
    with zipfile.ZipFile(path) as archive:
        member=sheet_paths(archive)[sheet]
        strings=shared_strings(archive)
        for number,cells in table_rows(archive,member):
            if number<=header_row:
                continue
            gene=contents(cells.get(gene_column),strings).strip()
            if gene not in requested:
                continue
            if gene in measurements:
                raise ValueError('Ambiguous repeated gene: '+gene)
            measurements[gene]={}
            for col in requested[gene]:
                value=contents(cells.get(col),strings).strip()
                measurements[gene][col]=math.nan if value in ('','NA','NaN','N/A','#N/A') else -float(value)
    if set(measurements)!=set(requested):
        raise ValueError('Some requested genes are absent')
    return measurements


def axes(path,sheet,gene_column,header_row):
    """Inventory the header and target labels without reading any measurement cells."""
    genes=[]
    header={}
    with zipfile.ZipFile(path) as archive:
        member=sheet_paths(archive)[sheet]
        strings=shared_strings(archive)
        for number,cells in table_rows(archive,member):
            if number==header_row:
                header={col:contents(cell,strings).strip() for col,cell in cells.items()}
            if number>header_row:
                gene=contents(cells.get(gene_column),strings).strip()
                if gene:
                    genes.append(gene)
    if not header:
        raise ValueError('Missing expected header')
    return header,genes
